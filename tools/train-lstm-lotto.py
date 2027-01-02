#!/usr/bin/env python3
"""LSTM 로또 실험 학습/예측 스크립트.

lotto-data.json 을 읽어 회차 순서와 LSTM 상태를 유지하며 번호별 출현 점수를 학습하고,
중복 없는 추천과 시간순 평가를 lstm-prediction.json 으로 저장한다.

주의: 공정한 독립 추첨에서는 과거 번호만으로 다음 당첨번호의 예측 우위를
기대할 수 없다. 모델과 통계 추천은 실험용이며 당첨 확률 상승을 의미하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEED = 42
NUM_RANGE = 45          # 번호 1..45
PICK = 6                # 한 세트 번호 개수
DEFAULT_WINDOW = 1      # 회차당 한 스텝, 이전 회차 정보는 LSTM 상태로 전달
DEFAULT_EPOCHS = 100
DEFAULT_BATCH = 1
LSTM_DROPOUT = 0.2
LSTM_L2 = 1e-4
MIN_TRAIN_SAMPLES = 50  # 이보다 적으면 학습 의미가 없어 중단

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "lotto-data.json"
OUT_PATH = ROOT / "lstm-prediction.json"
HISTORY_PATH = ROOT / "lstm-prediction-history.json"
REFIT_CACHE_PATH = ROOT / "lstm-refit-cache.json"
HISTORY_LIMIT = 200  # 이력 최대 보관 회차 수

VALIDATION_FRACTION = 0.1
MAX_CANDIDATE_ATTEMPT_FACTOR = 100

MODEL_NAME = "keras-stateful-lstm-tykimos-v3"
LSTM_METHOD = "lstm-stateful-ball-weighted-v3"
REFIT_METHOD = "lstm-refit-5-v1"
FULL_SPREAD_METHOD = "full-spread-45-v1"
FULL_SPREAD_SETS = 9
FULL_SPREAD_TEMPLATE: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5),
    (6, 7, 8, 9, 10, 11),
    (12, 13, 14, 15, 16, 17),
    (18, 19, 20, 21, 22, 23),
    (24, 25, 26, 27, 28, 29),
    (30, 31, 32, 33, 34, 35),
    (36, 37, 38, 39, 40, 41),
    (42, 43, 44, 0, 6, 12),
    (18, 24, 30, 36, 1, 7),
)
REFIT_INTERVAL = 5  # 학습 마감 회차를 5의 배수로 고정해 실전과 평가가 같은 주기로 재학습
REFERENCE_URL = "https://tykimos.github.io/2020/01/25/keras_lstm_lotto_v895/"
WARNING = (
    "번호별 모델 점수는 추천 가중치이며 조합의 당첨 확률이 아닙니다. "
    "로또는 독립시행이므로 이 결과는 실험용입니다."
)


def load_draws(path: Path) -> list[dict]:
    """lotto-data.json 을 읽어 검증된 회차를 오름차순(과거→최신)으로 반환."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schemaVersion") != 1 or not isinstance(raw.get("draws"), list):
        raise ValueError("lotto-data.json schema invalid")

    draws: list[dict] = []
    for d in raw["draws"]:
        nums = [int(n) for n in d.get("numbers", [])]
        if len(nums) != PICK or len(set(nums)) != PICK:
            continue
        if any(n < 1 or n > NUM_RANGE for n in nums):
            continue
        bonus = d.get("bonus")
        draws.append(
            {
                "round": int(d["round"]),
                "numbers": sorted(nums),
                "date": str(d.get("date", "")),
                "bonus": int(bonus) if isinstance(bonus, (int, float)) and 1 <= int(bonus) <= NUM_RANGE else None,
                "firstPrizeAmount": int(d.get("firstPrizeAmount") or 0),
                "firstWinnerCount": int(d["firstWinnerCount"]) if d.get("firstWinnerCount") is not None else None,
                "totalSellAmount": int(d.get("totalSellAmount") or 0),
            }
        )

    if not draws:
        raise ValueError("no valid draws in lotto-data.json")

    # 원본은 newest-first 이므로 반드시 회차 오름차순으로 정렬한다.
    draws.sort(key=lambda x: x["round"])
    return draws


def to_multihot(numbers: list[int]) -> np.ndarray:
    vec = np.zeros(NUM_RANGE, dtype=np.float32)
    for n in numbers:
        vec[n - 1] = 1.0
    return vec


def draws_to_multihot(draws: list[dict], dtype=np.float32) -> np.ndarray:
    """회차 목록을 (N, 45) 멀티핫 행렬로 일괄 변환한다."""
    matrix = np.zeros((len(draws), NUM_RANGE), dtype=dtype)
    if draws:
        indices = np.asarray([d["numbers"] for d in draws], dtype=np.intp) - 1
        matrix[np.arange(len(draws))[:, None], indices] = 1
    return matrix


def build_dataset(vectors: np.ndarray, window: int):
    """이전 회차 한 개를 입력하고 다음 회차를 정답으로 사용한다."""
    if window != 1:
        raise ValueError("stateful LSTM requires window=1")
    return vectors[:-1, np.newaxis, :], vectors[1:]


# --- 통계 가중 추천 -----------------------------------------------------------
# 번호 형태는 강제하지 않는다. 역대 1등 조합만 제외하고, 기존 통계 지표는
# 후보의 선택 가중치에만 반영한다. 모든 유효 후보의 선택 가중치는 0보다 크다.

STAT_WINDOW = 100   # 강세/소외 판정에 쓰는 최근 회차 수
STAT_SETS = 3
PATTERN_METHOD = "walk-forward-backtest-pattern-v1"
PATTERN_POOL_SIZE = 1024
PATTERN_LOOKBACK = 50
PATTERN_TRAIN_ROUNDS = 200
SELECTION_WARMUP = 50
EVALUATION_SEEDS = (42, 137, 2026)
COMPARISON_SETS = 2
UNPOPULAR_METHOD = "unpopular-prize-v1"
UNPOPULAR_FIRST_ROUND = 88  # 게임당 1,000원이 된 회차. 가격이 다른 이전 회차의 당첨금은 섞지 않는다
UNPOPULAR_POOL_SIZE = 1024
UNPOPULAR_RIDGE = 30
UNPOPULAR_WARMUP = 250


def consecutive_runs(nums: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    current = [nums[0]]
    for prev, cur in zip(nums, nums[1:]):
        if cur == prev + 1:
            current.append(cur)
        else:
            if len(current) >= 2:
                runs.append(current)
            current = [cur]
    if len(current) >= 2:
        runs.append(current)
    return runs


def matches_legacy_balance(nums: list[int]) -> bool:
    """과거 강제 조건이 현재 후보를 거르지 않는지 확인하기 위한 자체 테스트용."""
    odd = sum(1 for n in nums if n % 2)
    low = sum(1 for n in nums if n <= 22)
    total = sum(nums)
    digits = [n % 10 for n in nums]
    max_same_ending = max(digits.count(d) for d in digits)
    return (
        2 <= odd <= 4
        and 2 <= low <= 4
        and 90 <= total <= 180
        and max_same_ending <= 2
        and all(len(run) <= 2 for run in consecutive_runs(nums))
    )


def stat_weights(draws: list[dict]) -> np.ndarray:
    """최근 STAT_WINDOW 회차 빈도에 번호당 1을 더한 가중치 벡터."""
    recent = draws[-STAT_WINDOW:]
    if not recent:
        return np.ones(NUM_RANGE, dtype=np.float64)
    flat = np.asarray([n for draw in recent for n in draw["numbers"]], dtype=np.intp) - 1
    return np.bincount(flat, minlength=NUM_RANGE).astype(np.float64) + 1.0


def stat_recommendations(
    draws: list[dict],
    rng: np.random.Generator,
    count: int = STAT_SETS,
    forbidden: set[tuple[int, ...]] | frozenset[tuple[int, ...]] = frozenset(),
) -> list[dict]:
    """최근 100회 빈도에 번호당 1을 더한 가중 추출. 부족한 패턴은 보정하지 않는다."""
    weights = stat_weights(draws)
    hot = set(np.argsort(-weights, kind="stable")[:12] + 1)
    cold = set(np.argsort(weights, kind="stable")[:12] + 1)
    historical = {tuple(d["numbers"]) for d in draws} | set(forbidden)
    carry_pool = set(draws[-1]["numbers"])
    return [
        {
            "method": "weighted-statistical-v2",
            "numbers": cand,
            "reason": {
                "oddEven": f"{sum(n % 2 for n in cand)}:{sum(n % 2 == 0 for n in cand)}",
                "lowHigh": f"{sum(n <= 22 for n in cand)}:{sum(n > 22 for n in cand)}",
                "sum": sum(cand),
                "frequentNumbers": [n for n in cand if n in hot],
                "coldNumbers": [n for n in cand if n in cold],
                "carryOverNumbers": [n for n in cand if n in carry_pool],
                "endingNumbers": [],
                "consecutiveRuns": consecutive_runs(cand),
            },
        }
        for cand in generate_weighted_sets(weights, rng, count, historical)
    ]


def generate_weighted_sets(
    weights: np.ndarray,
    rng: np.random.Generator,
    count: int,
    forbidden: set[tuple[int, ...]] | frozenset[tuple[int, ...]] = frozenset(),
) -> list[list[int]]:
    probabilities = np.asarray(weights, dtype=np.float64)
    if (probabilities.shape != (NUM_RANGE,) or not np.all(np.isfinite(probabilities))
            or np.any(probabilities <= 0) or count < 1):
        raise ValueError("45 positive number weights required")
    probabilities = probabilities / probabilities.max()
    probabilities = probabilities / probabilities.sum()
    selected: set[tuple[int, ...]] = set()
    for _ in range(count * MAX_CANDIDATE_ATTEMPT_FACTOR):
        numbers = tuple(
            sorted(
                int(i) + 1
                for i in rng.choice(
                    NUM_RANGE, PICK, replace=False, p=probabilities
                )
            )
        )
        if numbers not in forbidden:
            selected.add(numbers)
            if len(selected) == count:
                return [list(numbers) for numbers in sorted(selected)]
    raise RuntimeError(f"weighted recommendation shortage: {len(selected)} < {count}")


def full_spread_recommendations(
    rng: np.random.Generator,
    forbidden: set[tuple[int, ...]] | frozenset[tuple[int, ...]] = frozenset(),
) -> list[dict]:
    """9게임으로 1~45번 전체를 고르게 덮는다 (세트 간 중복 <= 1, 번호당 1~2회)."""
    pool = np.arange(1, NUM_RANGE + 1)
    for _ in range(MAX_CANDIDATE_ATTEMPT_FACTOR):
        perm = rng.permutation(pool)
        tickets = [tuple(sorted(int(perm[idx]) for idx in group)) for group in FULL_SPREAD_TEMPLATE]
        if len(set(tickets)) == FULL_SPREAD_SETS and not any(t in forbidden for t in tickets):
            return [{"method": FULL_SPREAD_METHOD, "numbers": list(t)} for t in tickets]
    raise RuntimeError("full-spread recommendation failed to avoid forbidden draws")


def match_summary(matches: np.ndarray, baseline: np.ndarray, *, compare_three_plus: bool = False) -> dict:
    """같은 회차의 세트/시드를 묶어 재표집하며 독립 표본으로 과대 계산하지 않는다."""
    count = len(matches)
    if not count:
        return {"meanMatches": None, "threePlusRate": None,
                "differenceVsRandom": None, "differenceCI95": None, "evidence": "insufficient-data"}
    if compare_three_plus:
        differences = (matches >= 3).astype(int) - (baseline >= 3).astype(int)
    else:
        differences = matches - baseline
    differences = differences.reshape(count, -1).mean(axis=1)
    interval = None
    if count >= 2:
        # ponytail: 회차 단위 IID bootstrap; 회차 의존성을 분석할 때 block bootstrap으로 교체.
        indices = np.random.default_rng(SEED).integers(count, size=(2000, count))
        interval = [round(float(v), 4) for v in np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])]
    return {
        "meanMatches": round(float(np.mean(matches)), 4),
        "threePlusRate": round(float(np.mean(matches >= 3)), 4),
        "differenceVsRandom": round(float(np.mean(differences)), 4),
        "differenceCI95": interval,
        "evidence": "above-random" if count >= SELECTION_WARMUP and interval[0] > 0 else "not-established",
    }


PAIR_LEFT, PAIR_RIGHT = np.triu_indices(PICK, k=1)
INDICATOR_LEVELS = np.arange(1, 4, dtype=np.int64)
NUMBER_ENDINGS = (np.arange(NUM_RANGE, dtype=np.int64) + 1) % 10
NUMBER_ZONES = np.arange(NUM_RANGE, dtype=np.int64) // 10
ZONE_SHARE = np.bincount(NUMBER_ZONES) / NUM_RANGE
ZONE_STD = np.sqrt(20 * PICK * ZONE_SHARE * (1 - ZONE_SHARE) * (NUM_RANGE - PICK) / (NUM_RANGE - 1))
PACK_WEIGHTS = np.array([46**5, 46**4, 46**3, 46**2, 46, 1], dtype=np.int64)


def _pack_ticket(ticket: tuple[int, ...]) -> int:
    key = 0
    for value in ticket:
        key = key * 46 + int(value)
    return key


def pair_counts(tickets):
    differences = tickets[:, PAIR_RIGHT] - tickets[:, PAIR_LEFT]
    return [(differences == step).sum(axis=1) for step in (1, 2, 3)]


def follower_masks(previous):
    """직전 회차의 중복 끝수를 가진 새 번호와 ±1 이웃수를 표시한다."""
    present = previous.astype(bool, copy=False)
    counts = np.bincount(NUMBER_ENDINGS[present], minlength=10)
    new_endings = (counts[NUMBER_ENDINGS] >= 2) & (~present)
    neighbors = np.zeros(NUM_RANGE, dtype=bool)
    neighbors[1:] |= present[:-1]
    neighbors[:-1] |= present[1:]
    return new_endings, neighbors


def sample_pattern_pool(target_round: int, forbidden: set[tuple[int, ...]] | set[int]) -> np.ndarray:
    """회차별 결정론적 후보 풀(0-indexed). 고정 풀 편향을 피하면서 실전과 백테스트를 일치시킨다."""
    pool_rng = round_rng(target_round, 11)
    if forbidden and isinstance(next(iter(forbidden)), tuple):
        forbidden_keys = {_pack_ticket(t) for t in forbidden}
    else:
        forbidden_keys = forbidden
    seen: set[int] = set()
    chunks: list[np.ndarray] = []
    collected = 0
    while collected < PATTERN_POOL_SIZE:
        batch = np.argpartition(pool_rng.random((PATTERN_POOL_SIZE, NUM_RANGE)), PICK, axis=1)[:, :PICK]
        batch.sort(axis=1)
        keys = (batch @ PACK_WEIGHTS).tolist()
        if collected == 0 and len(set(keys)) == PATTERN_POOL_SIZE and forbidden_keys.isdisjoint(keys):
            return batch.astype(np.int64, copy=False)
        keep: list[int] = []
        for idx, key in enumerate(keys):
            if key not in seen and key not in forbidden_keys:
                seen.add(key)
                keep.append(idx)
                collected += 1
                if collected == PATTERN_POOL_SIZE:
                    break
        if keep:
            chunks.append(batch[keep])
    return np.concatenate(chunks, axis=0).astype(np.int64, copy=False)


def build_backtest_recommendations(draws: list[dict]) -> tuple[dict, list[dict]]:
    """회차마다 새 후보 풀을 채점하고, 해당 회차의 당첨번호는 선택 후에만 학습한다."""
    rng = np.random.default_rng(SEED)
    frequency_ties = rng.permutation(NUM_RANGE)
    zone_count = len(ZONE_SHARE)

    draw_indices = np.asarray([draw["numbers"] for draw in draws], dtype=np.int64) - 1 if draws else np.empty((0, PICK), dtype=np.int64)
    vectors = draws_to_multihot(draws, dtype=np.int64)
    packed_winners = (draw_indices @ PACK_WEIGHTS).tolist() if len(draws) else []
    gaps = np.zeros(NUM_RANGE, dtype=np.int64)
    frequency = np.zeros(NUM_RANGE, dtype=np.int64)
    recent20 = np.zeros(NUM_RANGE, dtype=np.int64)
    seen_winners: set[int] = set()
    shape_count = 5
    feature_count = (shape_count + 7) * 3
    raw_features = np.empty((PATTERN_POOL_SIZE, feature_count), dtype=np.float64)
    gram = np.zeros((feature_count, feature_count), dtype=np.float64)
    hit_products = np.zeros(feature_count, dtype=np.float64)
    matches, baseline = [], []
    recommendation = []
    scoring = None
    first_test = PATTERN_LOOKBACK + PATTERN_TRAIN_ROUNDS

    for index in range(len(draws) + 1):
        if index >= PATTERN_LOOKBACK:
            target_round = draws[index]["round"] if index < len(draws) else draws[-1]["round"] + 1
            tickets = sample_pattern_pool(target_round, seen_winners)
            sorted_endings = np.sort(NUMBER_ENDINGS[tickets], axis=1)
            repeated_endings = (sorted_endings[:, 1:] == sorted_endings[:, :-1]).sum(axis=1)
            ticket_zones = NUMBER_ZONES[tickets]
            largest_zone = np.maximum.reduce([(ticket_zones == z).sum(axis=1) for z in range(zone_count)])
            p1, p2, p3 = pair_counts(tickets)

            cold = np.zeros(NUM_RANGE, dtype=bool)
            cold[np.lexsort((frequency_ties, frequency))[:9]] = True
            zone_counts = np.bincount(NUMBER_ZONES, weights=recent20, minlength=zone_count)
            zone_order = np.argsort((zone_counts - 20 * PICK * ZONE_SHARE) / ZONE_STD, kind="stable")
            new_endings, neighbors = follower_masks(vectors[index - 1])
            # 번호 묶음별로 조합에 포함된 개수를 센다.
            masks = (vectors[index - 1] > 0, cold, gaps >= 15, NUMBER_ZONES == zone_order[0],
                     NUMBER_ZONES == zone_order[-1], new_endings, neighbors)
            mask_matrix = np.column_stack(masks).astype(np.int64)
            mask_counts = mask_matrix[tickets[:, 0]].copy()
            for col in range(1, PICK):
                mask_counts += mask_matrix[tickets[:, col]]

            all_counts = np.column_stack((repeated_endings, p1, p2, p3, largest_zone, mask_counts))
            np.minimum(all_counts, 3, out=all_counts)
            raw_features[:] = (all_counts[:, :, None] == INDICATOR_LEVELS).reshape(PATTERN_POOL_SIZE, feature_count)
            features = raw_features - raw_features.mean(axis=0)
            if index >= first_test:
                weights = np.linalg.solve(gram + np.diag(0.1 * gram.diagonal() + 1e-6), hit_products)
                chosen = int(np.argmax(features @ weights))
                if index == len(draws):
                    recommendation = [{"method": PATTERN_METHOD, "numbers": (tickets[chosen] + 1).tolist()}]
                    # 화면의 제외수 추천이 같은 점수를 계산하는 데 쓴다. score는 두 구현의 일치 확인용.
                    table = weights.reshape(-1, 3).tolist()
                    scoring = {
                        "shapeWeights": table[:shape_count],
                        "numberGroups": [{"numbers": (np.flatnonzero(mask) + 1).tolist(), "weights": row}
                                         for mask, row in zip(masks, table[shape_count:])],
                        "score": float(raw_features[chosen] @ weights),
                    }
                    break
                random_ticket = int(round_rng(target_round, 12).integers(len(tickets)))
                matches.append(int(vectors[index, tickets[chosen]].sum()))
                baseline.append(int(vectors[index, tickets[random_ticket]].sum()))
            if index < len(draws):
                hits = (vectors[index, tickets].sum(axis=1) >= 3).astype(np.float64)
                hit_products += features.T @ (hits - hits.mean())
                gram += features.T @ features
        if index < len(draws):
            row_vec = vectors[index]
            gaps = np.where(row_vec, 0, gaps + 1)
            frequency += row_vec
            if index >= PATTERN_LOOKBACK:
                frequency -= vectors[index - PATTERN_LOOKBACK]
            recent20 += row_vec
            if index >= 20:
                recent20 -= vectors[index - 20]
            seen_winners.add(packed_winners[index])

    matches, baseline = np.asarray(matches), np.asarray(baseline)
    summary = match_summary(matches, baseline, compare_three_plus=True)
    summary.update({
        "metric": "three-plus-rate-per-set",
        "evaluationMode": "prequential-pattern-dynamic-v2",
        "selectedMethod": "pattern-score",
        "candidateCount": PATTERN_POOL_SIZE,
        "warmupRounds": first_test,
        "testedRounds": len(matches),
        "setsPerMethod": 1,
        "threePlusHits": int(np.count_nonzero(matches >= 3)),
        "randomThreePlusHits": int(np.count_nonzero(baseline >= 3)),
        "randomBaseline": round(float(np.mean(baseline >= 3)), 4) if baseline.size else None,
        "scoring": scoring,
    })
    return summary, recommendation


def popularity_features(sets: list[list[int]]) -> np.ndarray:
    """번호 45개의 포함 여부와 연속 번호 쌍이 1개, 2개, 3개 이상인지 여부.

    쌍이 1~2개면 덜 고르지만 3개 이상이면 오히려 많이 고르는 조합이라 개수에 비례시키지 않는다.
    """
    arr = np.asarray(sets, dtype=np.intp)
    out = np.zeros((len(arr), NUM_RANGE + 3), dtype=np.float32)
    if len(arr):
        out[np.arange(len(arr))[:, None], arr - 1] = 1.0
        pairs = np.minimum((np.diff(arr, axis=1) == 1).sum(axis=1), 3)
        out[:, NUM_RANGE:] = pairs[:, None] == INDICATOR_LEVELS
    return out


def _paid_draws_for_unpopular(draws: list[dict]) -> list[dict]:
    """게임당 1,000원 이후 유상 당첨 회차만 추출. 1등 당첨자 수가 0인 이월 회차는 제외한다."""
    return [
        d for d in draws
        if d["round"] >= UNPOPULAR_FIRST_ROUND
        and d.get("firstPrizeAmount", 0) > 0
        and (d.get("firstWinnerCount") is None or d.get("firstWinnerCount", 0) > 0)
    ]


def _fit_unpopular_ridge(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=0)
    return np.linalg.solve(
        centered.T @ centered + UNPOPULAR_RIDGE * np.eye(x.shape[1]),
        centered.T @ (y - y.mean()),
    )


def unpopular_weights(draws: list[dict]) -> np.ndarray | None:
    """popularity_features 순서의 가중치. 클수록 1인당 1등 당첨금이 컸던(덜 고르는) 특성.

    1인당 1등 당첨금은 (총 1등 상금 풀 / 당첨자 수)이므로 판매액 증가 효과는 분자·분모에서
    상쇄되어 순수 선택 인기도의 역수를 반영한다.
    """
    paid = _paid_draws_for_unpopular(draws)
    if len(paid) < MIN_TRAIN_SAMPLES:
        return None
    x = popularity_features([d["numbers"] for d in paid])
    y = np.log([d["firstPrizeAmount"] for d in paid])
    return _fit_unpopular_ridge(x, y)


def build_unpopular_backtest(draws: list[dict]) -> dict:
    """시점 제한(Walk-Forward) 비인기 조합 백테스트. 각 회차는 직전 회차까지로만 학습해 채점한다."""
    paid = _paid_draws_for_unpopular(draws)
    if len(paid) <= UNPOPULAR_WARMUP:
        return {
            "evaluationMode": "walk-forward-unpopular-v1",
            "warmupRounds": UNPOPULAR_WARMUP,
            "testedRounds": 0,
            "correlation": None,
            "topQuartileMeanPrize": None,
            "bottomQuartileMeanPrize": None,
            "topVsBottomLift": None,
            "liftCI95": None,
            "evidence": "insufficient-data",
        }
    x = popularity_features([d["numbers"] for d in paid]).astype(np.float64)
    prizes = np.array([d["firstPrizeAmount"] for d in paid], dtype=np.float64)
    y = np.log(prizes)
    n_features = x.shape[1]
    ridge_eye = UNPOPULAR_RIDGE * np.eye(n_features, dtype=np.float64)
    # 충분통계량(S_xx, S_x, S_xy, S_y)을 O(d^2)로 누적해 회차별 Ridge 학습을 가속한다.
    x_init, y_init = x[:UNPOPULAR_WARMUP], y[:UNPOPULAR_WARMUP]
    s_xx = x_init.T @ x_init
    s_x = x_init.sum(axis=0)
    s_xy = x_init.T @ y_init
    s_y = float(y_init.sum())
    preds = np.empty(len(paid) - UNPOPULAR_WARMUP, dtype=np.float64)
    for idx in range(UNPOPULAR_WARMUP, len(paid)):
        inv_n = 1.0 / idx
        w = np.linalg.solve(s_xx - np.outer(s_x, s_x) * inv_n + ridge_eye, s_xy - s_x * (s_y * inv_n))
        xi = x[idx]
        yi = y[idx]
        preds[idx - UNPOPULAR_WARMUP] = float(xi @ w)
        s_xx += np.outer(xi, xi)
        s_x += xi
        s_xy += xi * yi
        s_y += float(yi)

    actual_y = y[UNPOPULAR_WARMUP:]
    actual_prizes = prizes[UNPOPULAR_WARMUP:]
    corr = float(np.corrcoef(preds, actual_y)[0, 1]) if np.std(preds) > 0 and np.std(actual_y) > 0 else 0.0
    q_low, q_high = (float(v) for v in np.quantile(preds, [0.25, 0.75]))
    top_mask = preds >= q_high
    bot_mask = preds <= q_low
    lift = float(np.exp(actual_y[top_mask].mean() - actual_y[bot_mask].mean()) - 1.0)
    n = len(preds)
    samples = np.random.default_rng(SEED).integers(n, size=(2000, n))
    sp = preds[samples]
    sy = actual_y[samples]
    q_low_b, q_high_b = np.quantile(sp, [0.25, 0.75], axis=1)
    top_m = sp >= q_high_b[:, None]
    bot_m = sp <= q_low_b[:, None]
    top_mean = (sy * top_m).sum(axis=1) / top_m.sum(axis=1)
    bot_mean = (sy * bot_m).sum(axis=1) / bot_m.sum(axis=1)
    boot_lifts = np.exp(top_mean - bot_mean) - 1.0
    ci = [round(float(v), 4) for v in np.quantile(boot_lifts, [0.025, 0.975])]
    return {
        "evaluationMode": "walk-forward-unpopular-v1",
        "warmupRounds": UNPOPULAR_WARMUP,
        "testedRounds": int(n),
        "correlation": round(corr, 4),
        "topQuartileMeanPrize": int(round(float(actual_prizes[top_mask].mean()))),
        "bottomQuartileMeanPrize": int(round(float(actual_prizes[bot_mask].mean()))),
        "topVsBottomLift": round(lift, 4),
        "liftCI95": ci,
        "evidence": "above-baseline" if n >= SELECTION_WARMUP and ci[0] > 0 else "not-established",
    }


def unpopular_recommendation(
    draws: list[dict], rng: np.random.Generator,
    forbidden: set[tuple[int, ...]] | frozenset[tuple[int, ...]] = frozenset(),
    weights: np.ndarray | None = None,
) -> list[dict]:
    """무작위 후보 중 1인당 1등 당첨금이 가장 클 것으로 추정되는(사람들이 덜 고르는) 조합.

    당첨 확률은 다른 조합과 같고, 당첨됐을 때 나눠 갖는 인원만 줄이려는 추천이다.
    """
    if weights is None:
        weights = unpopular_weights(draws)
    if weights is None:
        return []
    # 전체 조합의 최댓값은 매주 거의 같으므로 회차별 무작위 후보 안에서 고른다.
    pool = generate_weighted_sets(np.ones(NUM_RANGE), rng, UNPOPULAR_POOL_SIZE,
                                  {tuple(d["numbers"]) for d in draws} | set(forbidden))
    return [{"method": UNPOPULAR_METHOD, "numbers": pool[int(np.argmax(popularity_features(pool) @ weights))]}]


# --- 예측 이력(성적표) 관리 ---------------------------------------------------
# lstm-prediction.json 은 매주 덮어써지므로, 회차별 예측과 실제 당첨 결과 대조를
# lstm-prediction-history.json 에 누적한다. 학습과 같은 커밋으로 CI가 관리한다.


def load_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if raw.get("schemaVersion") == 1 and isinstance(raw.get("entries"), list):
        return [e for e in raw["entries"] if isinstance(e.get("targetRound"), int)]
    return []


def prediction_to_entry(pred: dict) -> dict | None:
    if not isinstance(pred.get("targetRound"), int):
        return None
    recs = pred.get("recommendations")
    if not isinstance(recs, list) or not recs:
        return None
    return {
        "targetRound": pred["targetRound"],
        "sourceLatestRound": pred.get("sourceLatestRound"),
        "trainedAt": pred.get("trainedAt"),
        "model": pred.get("model"),
        "recommendations": recs,
        "result": None,
    }


def upsert_entry(entries: list[dict], entry: dict, replace: bool) -> list[dict]:
    """같은 targetRound 항목이 있으면 replace 여부에 따라 교체하거나 유지."""
    exists = any(e["targetRound"] == entry["targetRound"] for e in entries)
    if exists and not replace:
        return entries
    kept = [e for e in entries if e["targetRound"] != entry["targetRound"]]
    return kept + [entry]


def reconcile_history(entries: list[dict], draws: list[dict]) -> list[dict]:
    """결과 미확정 항목을 실제 당첨번호와 대조해 적중 개수를 기록."""
    by_round = {d["round"]: d for d in draws}
    for entry in entries:
        if entry.get("result"):
            continue
        draw = by_round.get(entry["targetRound"])
        if not draw:
            continue
        winning = set(draw["numbers"])
        bonus = draw.get("bonus")
        entry["result"] = {
            "date": draw.get("date", ""),
            "winningNumbers": draw["numbers"],
            "bonus": bonus,
            "matches": [
                {
                    "method": rec.get("method", ""),
                    "matchCount": len(winning & set(rec.get("numbers", []))),
                    "bonusMatched": bonus is not None
                    and bonus in rec.get("numbers", [])
                    and len(winning & set(rec.get("numbers", []))) < PICK,
                }
                for rec in entry.get("recommendations", [])
            ],
        }
    return entries


def save_history(path: Path, entries: list[dict]) -> None:
    entries = sorted(entries, key=lambda e: e["targetRound"], reverse=True)[:HISTORY_LIMIT]
    path.write_text(
        json.dumps({"schemaVersion": 1, "entries": entries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def update_history(new_prediction: dict, draws: list[dict]) -> None:
    entries = load_history(HISTORY_PATH)

    # 덮어쓰기 전의 기존 예측이 이력에 없으면 보존 (최초 부트스트랩용)
    if OUT_PATH.exists():
        try:
            prev = prediction_to_entry(json.loads(OUT_PATH.read_text(encoding="utf-8")))
            if prev:
                entries = upsert_entry(entries, prev, replace=False)
        except (json.JSONDecodeError, OSError):
            pass

    entries = upsert_entry(entries, prediction_to_entry(new_prediction), replace=True)
    entries = reconcile_history(entries, draws)
    save_history(HISTORY_PATH, entries)


def build_number_model(tf, window: int):
    if window != 1:
        raise ValueError("stateful LSTM requires window=1")
    reg = tf.keras.regularizers.l2(LSTM_L2)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(batch_shape=(1, 1, NUM_RANGE)),
        tf.keras.layers.LSTM(128, stateful=True, kernel_regularizer=reg),
        tf.keras.layers.Dropout(LSTM_DROPOUT, seed=SEED),
        tf.keras.layers.Dense(NUM_RANGE, activation="sigmoid", kernel_regularizer=reg),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    return model


def fit_stateful(tf, model, x: np.ndarray, y: np.ndarray, epochs: int):
    class ResetState(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.model.layers[0].reset_states()

    return model.fit(x, y, epochs=epochs, batch_size=1, shuffle=False,
                     callbacks=[ResetState()], verbose=2)


def predict_stateful(model, inputs: np.ndarray) -> np.ndarray:
    """고정 가중치로 처음부터 재생해 학습 상태나 이전 추론 상태를 제거한다."""
    model.layers[0].reset_states()
    return model.predict(inputs, batch_size=1, verbose=0)


def apply_temperature(scores: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature Scaling으로 과신된 확률을 보정한다 (T > 1이면 극단값을 완화)."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive")
    clipped = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)) / float(temperature)
    logits = np.clip(logits, -15.0, 15.0)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def fit_temperature(targets: np.ndarray, scores: np.ndarray) -> float:
    """검증 구간 데이터만 사용해 NLL(Binary Cross-Entropy)을 최소화하는 온도 T를 찾는다."""
    y = np.asarray(targets, dtype=np.float64)
    clipped = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))

    def bce(temp: float) -> float:
        scaled = np.clip(logits / temp, -40.0, 40.0)
        # log(1 + exp(z)) - y*z (numerically stable BCE)
        loss = np.logaddexp(0.0, scaled) - y * scaled
        return float(np.mean(loss))

    grid = np.geomspace(0.25, 25.0, 60)
    losses = [bce(float(t)) for t in grid]
    best_idx = int(np.argmin(losses))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(30):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if bce(c) < bce(d):
            hi = d
        else:
            lo = c
    return round(float((lo + hi) / 2.0), 4)


def binary_auc(targets: np.ndarray, scores: np.ndarray) -> float:
    """TF 없이 계산하는 다중 레이블 매크로 ROC-AUC (refit 모델 평가 겸용)."""
    y = np.asarray(targets, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    aucs = []
    for col in range(y.shape[1]):
        yc, sc = y[:, col], s[:, col]
        pos = yc > 0.5
        n_pos = int(pos.sum())
        n_neg = len(yc) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        order = np.argsort(sc, kind="mergesort")
        sorted_sc = sc[order]
        ranks = np.empty(len(sc), dtype=np.float64)
        i = 0
        while i < len(sc):
            j = i + 1
            while j < len(sc) and sorted_sc[j] == sorted_sc[i]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
            i = j
        aucs.append((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    return float(np.mean(aucs)) if aucs else 0.5


def ball_counts(scores: np.ndarray) -> np.ndarray:
    """원문의 공 개수 int(score * 100 + 1). 점수 0인 번호에도 공 1개."""
    values = np.asarray(scores, dtype=np.float64)
    if (values.shape != (NUM_RANGE,) or not np.all(np.isfinite(values))
            or np.any((values < 0) | (values > 1))):
        raise ValueError("45 finite scores in [0, 1] required")
    return (values * 100 + 1).astype(np.int64)


def lstm_recommendations(
    scores: np.ndarray, rng: np.random.Generator,
    count: int = 2, forbidden: set[tuple[int, ...]] | frozenset[tuple[int, ...]] = frozenset(),
) -> list[dict]:
    # 중복 번호를 다시 뽑는 원문의 공 추출과 동일한 분포의 가중 비복원 추출.
    return [{"method": LSTM_METHOD, "numbers": numbers}
            for numbers in generate_weighted_sets(ball_counts(scores), rng, count, forbidden)]


def number_metrics(tf, targets: np.ndarray, scores: np.ndarray) -> dict:
    auc = tf.keras.metrics.AUC(multi_label=True, num_labels=NUM_RANGE)
    auc.update_state(targets, scores)
    return {"auc": float(auc.result().numpy()),
            "loss": float(tf.reduce_mean(tf.keras.losses.binary_crossentropy(targets, scores)).numpy())}


def lstm_comparison_matches(
    draws: list[dict],
    target_index: int,
    weights: np.ndarray,
    forbidden: set[tuple[int, ...]] | frozenset[tuple[int, ...]] | None = None,
) -> np.ndarray:
    """특정 회차에서 LSTM/재학습 가중치만 평가한다 (불필요한 균등·통계 재추출 생략)."""
    if forbidden is None:
        forbidden = {tuple(draw["numbers"]) for draw in draws[:target_index]}
    winning = set(draws[target_index]["numbers"])
    counts = ball_counts(weights)
    round_offset = draws[target_index]["round"] * 100
    result = np.zeros((len(EVALUATION_SEEDS), COMPARISON_SETS))
    for seed_index, seed in enumerate(EVALUATION_SEEDS):
        group = generate_weighted_sets(counts, np.random.default_rng(seed + round_offset), COMPARISON_SETS, forbidden)
        result[seed_index] = [len(winning & set(numbers)) for numbers in group]
    return result


def comparison_matches(
    draws: list[dict],
    target_index: int,
    weights: np.ndarray,
    forbidden: set[tuple[int, ...]] | frozenset[tuple[int, ...]] | None = None,
) -> np.ndarray:
    history = draws[:target_index]
    if forbidden is None:
        forbidden = {tuple(draw["numbers"]) for draw in history}
    winning = set(draws[target_index]["numbers"])
    uniform_w = np.ones(NUM_RANGE, dtype=np.float64)
    stat_w = stat_weights(history)
    lstm_w = ball_counts(weights)
    round_offset = draws[target_index]["round"] * 100
    result = np.zeros((3, len(EVALUATION_SEEDS), COMPARISON_SETS))
    for seed_index, seed in enumerate(EVALUATION_SEEDS):
        run_seed = seed + round_offset
        groups = (
            generate_weighted_sets(uniform_w, np.random.default_rng(run_seed), COMPARISON_SETS, forbidden),
            generate_weighted_sets(stat_w, np.random.default_rng(run_seed), COMPARISON_SETS, forbidden),
            generate_weighted_sets(lstm_w, np.random.default_rng(run_seed), COMPARISON_SETS, forbidden),
        )
        for method, group in enumerate(groups):
            result[method, seed_index] = [len(winning & set(numbers)) for numbers in group]
    return result


def chronological_split(sample_count: int) -> tuple[int, int]:
    block = max(1, int(sample_count * VALIDATION_FRACTION))
    train_end, test_start = sample_count - 2 * block, sample_count - block
    if train_end < MIN_TRAIN_SAMPLES:
        raise ValueError("학습/검증/평가 구간을 만들기에 회차가 부족합니다")
    return train_end, test_start


def refit_cutoff(target_round: int) -> int:
    """target_round 예측에 쓰는 모델의 학습 마감 회차. target_round 이전의 REFIT_INTERVAL 배수."""
    return (target_round - 1) // REFIT_INTERVAL * REFIT_INTERVAL


def refit_train_count(rounds: np.ndarray, cutoff: int) -> int:
    """정답 회차가 cutoff 이하인 학습 샘플 수. 샘플 i의 정답은 rounds[i + 1]."""
    return int(np.searchsorted(rounds, cutoff, side="right")) - 1


def refit_cache_key(config: str, target_round: int, prior_vectors: np.ndarray) -> str:
    """설정, 대상 회차, 대상 이전 당첨번호가 모두 같을 때만 같은 키. 과거 데이터가 바뀌면 다시 학습."""
    digest = hashlib.sha256(f"{config}|{target_round}".encode())
    digest.update(np.ascontiguousarray(prior_vectors, dtype=np.float32).tobytes())
    return digest.hexdigest()


def load_refit_cache(path: Path) -> dict[str, list[float]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    scores = raw.get("scores") if isinstance(raw, dict) else None
    if not isinstance(scores, dict):
        return {}
    return {k: v for k, v in scores.items() if isinstance(v, list) and len(v) == NUM_RANGE}


def save_refit_cache(path: Path, scores: dict[str, list[float]]) -> None:
    # 현재 시험 구간 회차만 남겨 파일이 계속 커지지 않게 한다.
    path.write_text(json.dumps({"schemaVersion": 1, "scores": scores}) + "\n", encoding="utf-8")


def round_rng(target_round: int, offset: int) -> np.random.Generator:
    """회차별 난수열. 고정 시드는 가중치가 비슷한 주마다 같은 조합을 반복한다."""
    return np.random.default_rng(SEED + offset + target_round * 100)


def selftest() -> int:
    """TF 없이 시간순 평가, 추천 중복, 이력 보존을 검증한다."""
    draws = [
        {"round": r, "numbers": sorted(int(n) + 1 for n in
         np.random.default_rng(SEED + r).choice(NUM_RANGE, PICK, replace=False))}
        for r in range(1, 261)
    ]
    vectors = np.stack([to_multihot(d["numbers"]) for d in draws])
    x, y = build_dataset(vectors, DEFAULT_WINDOW)
    assert np.array_equal(x[0], vectors[:DEFAULT_WINDOW])
    assert np.array_equal(y[0], vectors[DEFAULT_WINDOW])
    assert chronological_split(len(x)) == (209, 234)
    assert np.array_equal(x[-1, 0], vectors[-2]) and np.array_equal(y[-1], vectors[-1])
    for bad in (np.full(NUM_RANGE, np.nan), np.full(NUM_RANGE, np.inf), np.zeros(NUM_RANGE)):
        try:
            generate_weighted_sets(bad, np.random.default_rng(SEED), 2)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid weights accepted")
    assert len(generate_weighted_sets(np.full(NUM_RANGE, 1e308), np.random.default_rng(SEED), 2)) == 2
    forbidden = {tuple(d["numbers"]) for d in draws}
    lstm = lstm_recommendations(np.ones(NUM_RANGE), np.random.default_rng(SEED), forbidden=forbidden)
    forbidden.update(tuple(r["numbers"]) for r in lstm)
    stats = stat_recommendations(draws, np.random.default_rng(SEED), forbidden=forbidden)
    assert stats == stat_recommendations(draws, np.random.default_rng(SEED), forbidden=forbidden)
    assert all(r["reason"]["endingNumbers"] == [] for r in stats)
    # 빈도 가중치가 거의 같은 연속 두 주에도 같은 조합을 반복하지 않는다.
    weekly = [{tuple(r["numbers"]) for r in stat_recommendations(draws[:n], round_rng(n + 1, 4))}
              for n in (259, 260)]
    assert not weekly[0] & weekly[1]
    samples = generate_weighted_sets(np.ones(NUM_RANGE), np.random.default_rng(SEED), 30)
    assert any(not matches_legacy_balance(c) for c in samples)
    forbidden.update(tuple(r["numbers"]) for r in stats)
    assert np.array_equal(pair_counts(np.array([[5, 6, 7, 9, 12, 15]])), [[2], [2], [3]])
    endings, neighbors = follower_masks(to_multihot([1, 3, 13, 21, 23, 45]))
    assert (np.flatnonzero(endings) + 1).tolist() == [11, 31, 33, 41, 43]
    assert (np.flatnonzero(neighbors) + 1).tolist() == [2, 4, 12, 14, 20, 22, 24, 44]
    summary, backtest = build_backtest_recommendations(draws)
    bundle = lstm + stats + backtest
    assert len(bundle) == len({tuple(r["numbers"]) for r in bundle}) == 6
    for rec in bundle:
        assert len(rec["numbers"]) == len(set(rec["numbers"])) == PICK
        assert all(1 <= n <= NUM_RANGE for n in rec["numbers"])
        assert tuple(rec["numbers"]) not in {tuple(d["numbers"]) for d in draws}
    assert summary["testedRounds"] == 10 and summary["setsPerMethod"] == 1
    assert len(summary["scoring"]["shapeWeights"]) == 5 and len(summary["scoring"]["numberGroups"]) == 7
    assert summary["scoring"]["numberGroups"][0]["numbers"] == draws[-1]["numbers"]
    assert len(backtest) == 1 and backtest[0]["method"] == PATTERN_METHOD
    # 직전까지의 실전 추천을 다음 회차로 채점하면 누적 백테스트 결과와 같아야 한다.
    previous, picks = build_backtest_recommendations(draws[:-1])
    hits = len(set(picks[0]["numbers"]) & set(draws[-1]["numbers"]))
    assert summary["threePlusHits"] == previous["threePlusHits"] + (hits >= 3)
    assert np.isclose(summary["meanMatches"] * 10, previous["meanMatches"] * 9 + hits, atol=0.001)
    weights = np.linspace(0, 1, NUM_RANGE)
    assert np.array_equal(draws_to_multihot(draws, dtype=np.float32), vectors)
    comp_205 = comparison_matches(draws, 205, weights)
    assert np.array_equal(comp_205, comparison_matches(draws[:206], 205, weights))
    assert np.array_equal(lstm_comparison_matches(draws, 205, weights), comp_205[2])
    comparison = comparison_matches(draws, 205, np.ones(NUM_RANGE))
    assert np.array_equal(comparison[0], comparison[2])
    matches = np.asarray([[[0, 3]], [[1, 4]]])
    metrics = match_summary(matches, np.zeros_like(matches))
    assert metrics["meanMatches"] == 2 and metrics["threePlusRate"] == 0.5
    assert metrics["differenceCI95"] == [1.5, 2.5]
    rate_metrics = match_summary(matches, np.zeros_like(matches), compare_three_plus=True)
    assert rate_metrics["differenceCI95"] == [0.5, 0.5]
    assert match_summary(matches, matches)["differenceCI95"] == [0, 0]
    fallback, picks = build_backtest_recommendations(draws[:249])
    assert not picks and fallback["selectedMethod"] == "pattern-score"
    assert fallback["meanMatches"] is None and fallback["testedRounds"] == 0
    # 비인기 조합: 1~22번이 많을수록 당첨금이 작은 자료에서는 23번 이상 위주로 고른다.
    assert unpopular_recommendation(draws, np.random.default_rng(SEED)) == []
    priced = [{**d, "firstPrizeAmount": int(4e9 * 0.7 ** sum(n <= 22 for n in d["numbers"]))} for d in draws]
    unpopular = unpopular_recommendation(priced, np.random.default_rng(SEED))
    assert len(unpopular) == 1 and sum(n <= 22 for n in unpopular[0]["numbers"]) <= 1
    blocked = {tuple(unpopular[0]["numbers"])}
    assert tuple(unpopular_recommendation(priced, np.random.default_rng(SEED), blocked)[0]["numbers"]) not in blocked
    # 게임당 2,000원이던 회차의 당첨금은 추정에 영향을 주지 않는다.
    old_price = [{**d, "firstPrizeAmount": d["round"] * 10 ** 9} if d["round"] < UNPOPULAR_FIRST_ROUND else d
                 for d in priced]
    assert unpopular_recommendation(old_price, np.random.default_rng(SEED)) == unpopular
    assert popularity_features([[1, 3, 5, 7, 9, 11], [1, 2, 5, 7, 9, 10], [1, 2, 3, 4, 5, 6]])[:, NUM_RANGE:].tolist() == [
        [0, 0, 0], [0, 1, 0], [0, 0, 1]]
    draw = {"round": 100, "numbers": [1, 2, 3, 4, 5, 6], "bonus": 7}
    pred = {"targetRound": 100, "sourceLatestRound": 99, "model": MODEL_NAME,
            "recommendations": [{"method": "m", "numbers": [1, 2, 3, 10, 11, 7]}]}
    entries = reconcile_history(upsert_entry([], prediction_to_entry(pred), replace=True), [draw])
    match = entries[0]["result"]["matches"][0]
    assert match["matchCount"] == 3 and match["bonusMatched"]
    assert entries[0]["model"] == MODEL_NAME
    assert upsert_entry(entries, prediction_to_entry(pred), replace=False) == entries
    entries = upsert_entry(entries, prediction_to_entry({**pred, "targetRound": 101}), replace=True)
    assert reconcile_history(entries, [draw])[-1]["result"] is None
    scores = np.zeros(NUM_RANGE)
    scores[:4] = [0, 0.2, 0.99, 1]
    assert ball_counts(scores)[:4].tolist() == [1, 21, 100, 101]
    assert np.all(ball_counts(np.zeros(NUM_RANGE)) == 1)
    for bad in (np.full(NUM_RANGE, np.nan), np.full(NUM_RANGE, -0.1), np.full(NUM_RANGE, 1.1)):
        try:
            ball_counts(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid model scores accepted")
    recs = lstm_recommendations(scores, np.random.default_rng(7))
    expected = generate_weighted_sets(ball_counts(scores), np.random.default_rng(7), 2)
    assert [rec["numbers"] for rec in recs] == expected
    # 원문의 공 박스와 가중치 변환이 동일한지 확인한다.
    box = np.repeat(np.arange(NUM_RANGE), ball_counts(scores))
    assert np.array_equal(np.bincount(box, minlength=NUM_RANGE), ball_counts(scores))
    # 5회 단위 학습: 예측 대상 회차와 그 이후 회차는 학습 샘플에 들어가지 않는다.
    assert [refit_cutoff(r) for r in (1250, 1251, 1255, 1256)] == [1245, 1250, 1250, 1255]
    rounds = np.array([d["round"] for d in draws])
    count = refit_train_count(rounds, refit_cutoff(251))
    assert count == 249 and np.array_equal(y[count - 1], vectors[rounds.tolist().index(250)])
    # 캐시 키: 같은 입력이면 같고, 대상 회차·설정·과거 당첨번호 중 하나라도 바뀌면 달라진다.
    key = refit_cache_key("c", 251, vectors[:250])
    assert key == refit_cache_key("c", 251, vectors[:250].copy())
    changed = vectors[:250].copy()
    changed[3] = np.roll(changed[3], 1)
    assert len({key, refit_cache_key("c", 252, vectors[:250]), refit_cache_key("d", 251, vectors[:250]),
                refit_cache_key("c", 251, changed)}) == 4
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "cache.json"
        assert load_refit_cache(path) == {}
        row = np.float32(np.linspace(0, 1, NUM_RANGE)).tolist()
        save_refit_cache(path, {key: row, "bad": [1.0]})
        assert load_refit_cache(path) == {key: row}
        assert np.array_equal(np.array(load_refit_cache(path)[key], dtype=np.float32), np.float32(row))
    spread = full_spread_recommendations(round_rng(261, 7), forbidden={tuple(d["numbers"]) for d in draws})
    spread_sets = [set(r["numbers"]) for r in spread]
    assert len(spread) == FULL_SPREAD_SETS and all(r["method"] == FULL_SPREAD_METHOD for r in spread)
    assert len(set.union(*spread_sets)) == NUM_RANGE
    assert max(len(a & b) for i, a in enumerate(spread_sets) for b in spread_sets[i + 1:]) <= 1
    counts = np.bincount([n for r in spread for n in r["numbers"]], minlength=NUM_RANGE + 1)[1:]
    assert counts.min() == 1 and counts.max() == 2
    assert not ({tuple(r["numbers"]) for r in spread} & {tuple(d["numbers"]) for d in draws})
    spread_next = full_spread_recommendations(round_rng(262, 7), forbidden={tuple(d["numbers"]) for d in draws})
    assert {tuple(r["numbers"]) for r in spread} != {tuple(r["numbers"]) for r in spread_next}
    # 확률 보정(Temperature Scaling): 과신된 예측을 검증 구간으로 보정하면 Brier 점수가 개선된다.
    overconfident = np.where(np.random.default_rng(SEED).random((60, NUM_RANGE)) < 0.2, 0.98, 0.002)
    val_targets = vectors[:60]
    temp = fit_temperature(val_targets, overconfident)
    calibrated = apply_temperature(overconfident, temp)
    assert temp > 1.0
    assert float(np.mean((calibrated - val_targets) ** 2)) < float(np.mean((overconfident - val_targets) ** 2))
    assert binary_auc(val_targets, val_targets) == 1.0
    assert binary_auc(val_targets, np.full_like(val_targets, 0.5)) == 0.5
    # 동적 패턴 풀: 회차가 다르면 서로 다른 후보 풀을 만들고, 역대 당첨 조합은 제외한다.
    pool_a = sample_pattern_pool(261, {(0, 1, 2, 3, 4, 5)})
    pool_b = sample_pattern_pool(262, {(0, 1, 2, 3, 4, 5)})
    assert not np.array_equal(pool_a, pool_b)
    assert (0, 1, 2, 3, 4, 5) not in {tuple(row.tolist()) for row in pool_a}
    # 시점 제한 비인기 조합 백테스트: 합성 데이터에서 양의 상관과 유의한 당첨금 상승을 확인.
    long_draws = [
        {"round": r, "numbers": sorted(int(n) + 1 for n in
         np.random.default_rng(SEED + r).choice(NUM_RANGE, PICK, replace=False))}
        for r in range(1, 451)
    ]
    long_priced = [{**d, "firstPrizeAmount": int(4e9 * 0.75 ** sum(n <= 22 for n in d["numbers"]))} for d in long_draws]
    unpop_bt = build_unpopular_backtest(long_priced)
    assert unpop_bt["testedRounds"] == len([d for d in long_priced if d["round"] >= UNPOPULAR_FIRST_ROUND]) - UNPOPULAR_WARMUP
    assert unpop_bt["correlation"] > 0.3 and unpop_bt["topVsBottomLift"] > 0 and unpop_bt["evidence"] == "above-baseline"
    assert build_unpopular_backtest(draws[:100])["evidence"] == "insufficient-data"
    print("selftest ok")
    return 0


def model_selftest() -> int:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    model = build_number_model(tf, 1)
    assert model.input_shape == (1, 1, NUM_RANGE)
    assert model.layers[0].stateful and model.layers[0].units == 128
    vectors = np.stack([to_multihot([r, r + 1, r + 2, r + 3, r + 4, r + 5]) for r in range(1, 10)])
    x, y = build_dataset(vectors, 1)
    initial = model.get_weights()
    fit_stateful(tf, model, x, y, 2)
    assert any(not np.array_equal(a, b) for a, b in zip(initial, model.get_weights()))
    scores = predict_stateful(model, vectors[:, np.newaxis, :])
    assert scores.shape == (len(vectors), NUM_RANGE)
    assert np.all(np.isfinite(scores)) and np.all((scores >= 0) & (scores <= 1))
    prefix = predict_stateful(model, vectors[:-1, np.newaxis, :])
    assert np.allclose(prefix, scores[:-1], atol=1e-6), "future input changed an earlier prediction"
    assert np.allclose(predict_stateful(model, vectors[:, np.newaxis, :]), scores, atol=1e-6)
    last_only = predict_stateful(model, vectors[-1:, np.newaxis, :])
    assert not np.allclose(last_only[0], scores[-1]), "history state was not carried"
    # 에포크 시작 시 오염된 상태를 초기화하는지 실제 학습으로 확인한다.
    # Keras 3 LSTM dropout의 내부 SeedGenerator 상태가 동일하도록 두 모델을 같은 시드로 생성한다.
    tf.keras.utils.set_random_seed(SEED)
    dirty = build_number_model(tf, 1)
    dirty.set_weights(initial)
    predict_stateful(dirty, vectors[:, np.newaxis, :])
    tf.keras.utils.set_random_seed(SEED)
    fit_stateful(tf, dirty, x, y, 1)

    tf.keras.utils.set_random_seed(SEED)
    clean = build_number_model(tf, 1)
    clean.set_weights(initial)
    tf.keras.utils.set_random_seed(SEED)
    fit_stateful(tf, clean, x, y, 1)
    assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(dirty.get_weights(), clean.get_weights()))
    print("stateful model selftest ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LSTM 로또 실험 학습/예측")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--selftest", action="store_true", help="추천/이력 핵심 로직 검증 (TF 불필요)")
    parser.add_argument("--model-selftest", action="store_true", help="TensorFlow 상태 전달/초기화 검증")
    parser.add_argument("--full-spread", action="store_true", help="9게임 1~45 전체 분산 추천 모드 (세트 간 중복 <= 1, 번호당 최대 2회)")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.model_selftest:
        return model_selftest()
    if args.window != 1 or args.batch_size != 1 or args.epochs < 1:
        parser.error("stateful LSTM requires window=1, batch-size=1 and positive epochs")

    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    draws = load_draws(DATA_PATH)
    source_latest = draws[-1]["round"]
    vectors = draws_to_multihot(draws, dtype=np.float32)
    x, y = build_dataset(vectors, args.window)
    train_end, test_start = chronological_split(len(x))
    model = build_number_model(tf, args.window)
    # 원문의 반복 학습 실험: epoch 수를 사전에 고정하고 검증/시험 결과로 고르지 않는다.
    fit_stateful(tf, model, x[:train_end], y[:train_end], args.epochs)
    # 학습 때 누적된 상태를 버리고 고정된 최종 가중치로 과거부터 순서대로 재생.
    evaluation_scores = predict_stateful(model, x)
    # 검증 구간만 사용해 확률 보정 온도를 학습 (시험 구간 유출 없음).
    calibration_temp = fit_temperature(y[train_end:test_start], evaluation_scores[train_end:test_start])
    validation = number_metrics(
        tf, y[train_end:test_start], apply_temperature(evaluation_scores[train_end:test_start], calibration_temp)
    )
    raw_test_scores = evaluation_scores[test_start:]
    test_scores = apply_temperature(raw_test_scores, calibration_temp)
    test_metrics = number_metrics(tf, y[test_start:], test_scores)
    matches = np.asarray([
        comparison_matches(draws, args.window + test_start + offset, weights)
        for offset, weights in enumerate(test_scores)
    ])
    # 5회 단위 학습: 회차마다 마감 회차까지 처음부터 학습한 모델로 예측한다. 실전 추천도 같은 규칙.
    # 이미 지난 회차의 점수는 캐시에서 읽고, 캐시가 없는 마감 회차와 실전 마감 회차만 학습한다.
    rounds = np.array([d["round"] for d in draws])
    test_targets = [int(r) for r in rounds[args.window + test_start:]]
    live_cutoff = refit_cutoff(source_latest + 1)
    config = f"{REFIT_METHOD}|{MODEL_NAME}|{args.epochs}|d{LSTM_DROPOUT}|l2{LSTM_L2}|{SEED}|{tf.__version__}"
    keys = [refit_cache_key(config, target, vectors[:args.window + test_start + offset])
            for offset, target in enumerate(test_targets)]
    cache = load_refit_cache(REFIT_CACHE_PATH)
    refit_test = np.array([cache.get(key, [np.nan] * NUM_RANGE) for key in keys], dtype=np.float32)
    missing = {refit_cutoff(t) for t, row in zip(test_targets, refit_test) if np.isnan(row).any()}
    for cutoff in sorted(missing | {live_cutoff}):
        count = refit_train_count(rounds, cutoff)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        refit_model = build_number_model(tf, args.window)
        fit_stateful(tf, refit_model, x[:count], y[:count], args.epochs)
        replay = predict_stateful(refit_model, vectors[:, np.newaxis, :])
        for offset, target in enumerate(test_targets):
            if refit_cutoff(target) == cutoff:
                refit_test[offset] = replay[test_start + offset]
        if cutoff == live_cutoff:
            refit_weights = replay[-1]
    trained = missing | {live_cutoff}
    print(f"refit cache: reused {sum(refit_cutoff(t) not in trained for t in test_targets)}"
          f"/{len(test_targets)} rounds, trained {len(trained)} models")
    save_refit_cache(REFIT_CACHE_PATH, dict(zip(keys, refit_test.tolist())))
    cal_refit_test = apply_temperature(refit_test, calibration_temp)
    refit_weights = apply_temperature(refit_weights, calibration_temp)
    refit_matches = np.asarray([
        lstm_comparison_matches(draws, args.window + test_start + offset, weights)
        for offset, weights in enumerate(cal_refit_test)
    ])
    comparison = {
        "evaluationMode": "chronological-stateful-holdout-v3",
        "model": MODEL_NAME,
        "trainingThroughRound": draws[args.window + train_end - 1]["round"],
        "validationThroughRound": draws[args.window + test_start - 1]["round"],
        "testStartRound": draws[args.window + test_start]["round"],
        "testEndRound": source_latest,
        "testedRounds": len(test_scores),
        "setsPerMethod": COMPARISON_SETS,
        "seedCount": len(EVALUATION_SEEDS),
        "lstmRefitDuringTest": False,
        "calibrationTemperature": calibration_temp,
        "testAuc": round(float(test_metrics["auc"]), 4),
        "brierScore": round(float(np.mean((test_scores - y[test_start:]) ** 2)), 6),
        "rawBrierScore": round(float(np.mean((raw_test_scores - y[test_start:]) ** 2)), 6),
        "uniformBrierScore": round(float(np.mean((PICK / NUM_RANGE - y[test_start:]) ** 2)), 6),
        "refitTestAuc": round(float(binary_auc(y[test_start:], cal_refit_test)), 4),
        "refitBrierScore": round(float(np.mean((cal_refit_test - y[test_start:]) ** 2)), 6),
        "methods": [
            {"method": method, **match_summary(matches[:, index], matches[:, 0])}
            for index, method in enumerate(("uniform", "weighted-statistical-v2", LSTM_METHOD))
        ] + [{"method": REFIT_METHOD, **match_summary(refit_matches, matches[:, 0])}],
        "refitInterval": REFIT_INTERVAL,
    }
    # 최종 추천은 전체 회차로 동일한 epoch 수만큼 새로 학습한다.
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = build_number_model(tf, args.window)
    fit_stateful(tf, model, x, y, args.epochs)
    # 최신 회차도 마지막 입력에 포함해야 다음 회차를 예측한다.
    raw_weights = predict_stateful(model, vectors[:, np.newaxis, :])[-1]
    weights = apply_temperature(raw_weights, calibration_temp)
    historical = {tuple(d["numbers"]) for d in draws}
    backtest, backtest_recs = build_backtest_recommendations(draws)
    unpopular_bt = build_unpopular_backtest(draws)
    reserved = {tuple(rec["numbers"]) for rec in backtest_recs}
    lstm = lstm_recommendations(weights, round_rng(source_latest + 1, 3), forbidden=historical | reserved)
    reserved |= {tuple(rec["numbers"]) for rec in lstm}
    refit = [{"method": REFIT_METHOD, "numbers": numbers} for numbers in generate_weighted_sets(
        ball_counts(refit_weights), round_rng(source_latest + 1, 5), 2, historical | reserved)]
    selected = reserved | {tuple(rec["numbers"]) for rec in refit}
    stats = stat_recommendations(draws, round_rng(source_latest + 1, 4), forbidden=selected)
    selected |= {tuple(rec["numbers"]) for rec in stats}
    prize_weights = unpopular_weights(draws)
    unpopular = unpopular_recommendation(draws, round_rng(source_latest + 1, 6), selected, weights=prize_weights)
    if args.full_spread:
        recommendations = full_spread_recommendations(round_rng(source_latest + 1, 7), forbidden=historical)
    else:
        recommendations = lstm + refit + stats + backtest_recs + unpopular
    number_sets = [set(rec["numbers"]) for rec in recommendations]
    if len({tuple(rec["numbers"]) for rec in recommendations}) != len(recommendations):
        raise ValueError("duplicate recommendation in bundle")
    result = {
        "schemaVersion": 2,
        "model": MODEL_NAME,
        "sourceLatestRound": source_latest,
        "targetRound": source_latest + 1,
        "trainedAt": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "window": args.window,
        "epochs": args.epochs,
        "stateful": True,
        "lstmUnits": 128,
        "batchSize": 1,
        "calibrationTemperature": calibration_temp,
        "referenceUrl": REFERENCE_URL,
        "sampling": "int(score * 100 + 1)",
        "numberScores": [float(score) for score in weights],
        "ballCounts": ball_counts(weights).tolist(),
        "refitTrainedThroughRound": live_cutoff,
        "trainSampleCount": len(x),
        "validationAuc": round(float(validation["auc"]), 4),
        "comparison": comparison,
        "backtest": backtest,
        "unpopularBacktest": unpopular_bt,
        "unpopularWeights": None if prize_weights is None else prize_weights.tolist(),
        "diversity": {
            "uniqueNumbers": len(set.union(*number_sets)),
            "maxSharedNumbers": max(len(a & b) for i, a in enumerate(number_sets) for b in number_sets[i + 1:]),
        },
        "recommendations": recommendations,
        "warning": WARNING,
    }
    update_history(result, draws)
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {OUT_PATH.name}: source={source_latest} target={source_latest + 1} "
          f"samples={len(x)} epochs={args.epochs} test_auc={comparison['testAuc']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
