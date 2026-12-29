import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
const script = html.match(/<script>([\s\S]*)<\/script>/)?.[1];
assert.ok(script, "page script missing");
const panels = new Map();
let data;
const api = runInNewContext(`${script}\n({ loadLstmPrediction, renderBacktestRecommendations,
  renderMethodComparison, renderBacktestMetrics, renderLstmScoreboard, renderRecommendations,
  finiteNumber, predictTransitionSet,
  analyzeLatestNumberFollowers, renderBriefing,
  cleanExcludeInput, parseExcluded, patternScore, generateExcludedSets,
  setPrediction(value) { lstmPrediction = value; } })`, {
  localStorage: { getItem: () => null },
  document: {
    querySelector(selector) {
      if (!panels.has(selector)) panels.set(selector, { addEventListener() {} });
      return panels.get(selector);
    },
    addEventListener() {},
  },
  fetch: async () => ({ ok: true, json: async () => data }),
  console,
});
assert.equal(api.finiteNumber(null), null);
assert.equal(api.finiteNumber(""), null);
assert.equal(api.finiteNumber(Infinity), null);
assert.equal(api.finiteNumber(0), 0);
assert.equal(api.renderBacktestRecommendations(null), "");
assert.equal(api.renderMethodComparison(null), "");

// Independent one-step prediction: A -> B -> A should select B, never the bonus.
const groupA = [1, 2, 3, 4, 5, 6];
const groupB = [11, 12, 13, 14, 15, 16];
const transitionDraws = [groupA, groupB, groupA].map((numbers, index) => ({
  round: index + 1, numbers, bonus: 45,
}));
const originalDraws = JSON.stringify(transitionDraws);
const transition = api.predictTransitionSet(transitionDraws);
assert.deepEqual(Array.from(transition.numbers), groupB);
assert.equal(transition.targetRound, 4);
assert.equal(transition.transitions, 2);
assert.equal(JSON.stringify(transitionDraws), originalDraws);
assert.equal(JSON.stringify(api.predictTransitionSet([...transitionDraws].reverse())), JSON.stringify(transition));
assert.deepEqual(Array.from(api.predictTransitionSet([
  ...transitionDraws, { round: 4, numbers: groupB, bonus: 45 },
]).numbers), groupA);
assert.equal(api.predictTransitionSet([]), null);
assert.equal(api.predictTransitionSet([transitionDraws[0]]), null);
assert.equal(api.predictTransitionSet([transitionDraws[0], transitionDraws[2]]), null);
assert.equal(api.predictTransitionSet([...transitionDraws, transitionDraws[0]]), null);
assert.equal(api.predictTransitionSet([transitionDraws[0], { round: 2, numbers: [0, 1, 2, 3, 4, 5], bonus: 45 }]), null);
assert.equal(api.predictTransitionSet([{}, {}]), null);
assert.equal(api.predictTransitionSet([...transitionDraws, { round: 5, numbers: groupB, bonus: 45 }]).transitions, 2);
assert.equal(transition.evaluation.testedRounds, 0);
assert.equal(transition.evaluation.differenceCI95, null);

// 최신 번호 보조 흐름: 최신 6개와 3개 겹친 회차(→20~25)가 1개씩 겹친 두 회차(→30 두 번)보다 크게 반영된다.
const followerDraws = [
  [1, 2, 3, 4, 5, 6], [30, 36, 37, 38, 39, 26], [1, 40, 41, 42, 43, 45],
  [30, 31, 32, 33, 34, 35], [1, 40, 41, 42, 43, 44], [20, 21, 22, 23, 24, 25], [1, 2, 3, 40, 41, 42],
].map((numbers, index) => ({ round: 7 - index, numbers, bonus: 45 }));
const followerOne = api.analyzeLatestNumberFollowers(followerDraws)[0];
assert.equal(followerOne.topNextNumbers[0].number, 30);
assert.deepEqual(Array.from(followerOne.weightedTopNumbers), [20, 21, 22]);

const drawData = JSON.parse(readFileSync(new URL("../lotto-data.json", import.meta.url), "utf8"));
api.renderBriefing(drawData, { preferences: { statWindow: 100 } });
const briefingPanel = panels.get("#briefingPanel").innerHTML;
assert.equal((briefingPanel.match(/class="inline-ball-list"/g) || []).length, 6);
assert.doesNotMatch(briefingPanel, /NaN|undefined|표본 부족/);
const liveTransition = api.predictTransitionSet(drawData.draws);
assert.equal(liveTransition.targetRound, drawData.latestRound + 1);
assert.equal(new Set(liveTransition.numbers).size, 6);
assert.ok(liveTransition.numbers.every((number) => Number.isInteger(number) && number >= 1 && number <= 45));
api.renderRecommendations({}, drawData);
const independentPanel = panels.get("#recommendPanel").innerHTML;
assert.match(independentPanel, /전체 1세트/);
assert.match(independentPanel, new RegExp(`${liveTransition.targetRound}회 추천 번호`));
assert.equal((independentPanel.match(/class="recommendation-card"/g) || []).length, 1);
assert.doesNotMatch(independentPanel, /NaN|undefined/);
assert.match(independentPanel, new RegExp(`평가 ${liveTransition.evaluation.testedRounds.toLocaleString()}회`));
assert.match(independentPanel, /이론 대비 차이 95% 구간 -?\d\.\d{3} ~ -?\d\.\d{3}/);

// 시간순 검증은 대상 회차를 뺀 이력으로 매번 다시 예측한 결과와 같아야 한다.
const early = [...drawData.draws].sort((a, b) => a.round - b.round).slice(0, 260);
const replayed = [];
for (let index = 201; index < early.length; index++) {
  const picked = api.predictTransitionSet(early.slice(0, index)).numbers;
  replayed.push(picked.filter((number) => early[index].numbers.includes(number)).length);
}
const walkForward = api.predictTransitionSet(early).evaluation;
assert.equal(walkForward.testedRounds, replayed.length);
assert.equal(walkForward.meanMatches, replayed.reduce((a, b) => a + b, 0) / replayed.length);
assert.equal(walkForward.threePlusRate, replayed.filter((count) => count >= 3).length / replayed.length);
api.renderRecommendations({}, { draws: early.slice(0, 100) });
assert.doesNotMatch(panels.get("#recommendPanel").innerHTML, /이론 대비 차이/);
console.log(`Transition prediction for round ${liveTransition.targetRound}: ${liveTransition.numbers.join(", ")}`);

const current = JSON.parse(readFileSync(new URL("../lstm-prediction.json", import.meta.url), "utf8"));
data = structuredClone(current);
delete data.comparison;
data.backtest = { selectedMethod: "uniform", meanMatches: null };
let prediction = await api.loadLstmPrediction();
assert.equal(prediction.backtest.randomBaseline, null);
assert.doesNotMatch(api.renderBacktestMetrics(prediction), /NaN|undefined/);
assert.doesNotMatch(api.renderBacktestRecommendations(prediction), /NaN|undefined/);

data.comparison = {
  evaluationMode: "chronological-holdout-v2", testStartRound: 1118, testEndRound: 1240,
  testedRounds: 123, setsPerMethod: 2, seedCount: 3,
  methods: [
    { method: "uniform", meanMatches: 0.8, threePlusRate: 0.02, differenceVsRandom: 0, differenceCI95: [0, 0] },
    { method: "lstm-number-weighted-v2", meanMatches: 0.81, threePlusRate: 0.03, differenceVsRandom: 0.01, differenceCI95: [-0.02, 0.04] },
    { method: "weighted-statistical-v2", meanMatches: 0.82, threePlusRate: 0.03, differenceVsRandom: 0.02, differenceCI95: [0.01, 0.03] },
    { method: "<img src=x onerror=alert(1)>" }, null,
  ],
};
data.backtest = {
  evaluationMode: "prequential-selection-v2", selectedMethod: "uniform", testedRounds: 990,
  warmupRounds: 50, seedCount: 3, meanMatches: 0.8, randomBaseline: 0.8,
  threePlusRate: 0.02, differenceCI95: [-0.01, 0.01],
};
prediction = await api.loadLstmPrediction();
const comparison = api.renderMethodComparison(prediction);
assert.match(comparison, /1118~1240회/);
assert.match(comparison, /0\.810개/);
assert.match(comparison, /-0\.020 ~ 0\.040/);
assert.doesNotMatch(comparison, /NaN|undefined|<img/);
const backtest = api.renderBacktestMetrics(prediction);
assert.match(backtest, /평가 990회/);
assert.match(backtest, /무작위 0\.800개/);
assert.doesNotMatch(backtest, /NaN|undefined/);
data.backtest = { ...data.backtest, metric: "three-plus-rate-per-set",
  threePlusRate: 0.024, randomBaseline: 0.025, differenceVsRandom: -0.001,
  differenceCI95: [-0.002, 0.001], uniformRounds: 900 };
const rateReport = api.renderBacktestMetrics(await api.loadLstmPrediction());
assert.match(rateReport, /세트당 3개 이상 적중률 2\.40%/);
assert.match(rateReport, /무작위 적중률 2\.50%/);
assert.match(rateReport, /적중률 차이 -0\.10%p/);
assert.match(rateReport, /95% 구간 -0\.20 ~ 0\.10%p/);
assert.match(rateReport, /무작위 선택 900회/);
data.comparison.testedRounds = 1;
data.comparison.methods[2].differenceCI95 = [null, 0.03];
assert.match(api.renderMethodComparison(await api.loadLstmPrediction()), /<td>-<\/td>/);

data = current;
prediction = await api.loadLstmPrediction();
assert.ok(prediction);
const patternCards = api.renderBacktestRecommendations(prediction);
assert.match(patternCards, /패턴 점수 백테스트/);
assert.equal((patternCards.match(/class="recommendation-card"/g) || []).length, 1);
assert.match(api.renderBacktestMetrics(prediction), /선택 패턴 점수/);
api.setPrediction(prediction);
api.renderRecommendations({}, drawData);
assert.match(panels.get("#recommendPanel").innerHTML, new RegExp(`전체 ${prediction.recommendations.length + 1}세트`));
assert.doesNotMatch(panels.get("#recommendPanel").innerHTML, /<p[ >]/);
// 비인기 조합은 통계 묶음과 섞이지 않고 따로 표시한다.
const cardsIn = (title) => (panels.get("#recommendPanel").innerHTML
  .match(new RegExp(`<h3>${title}</h3>[\\s\\S]*?</section>`))?.[0].match(/class="recommendation-card"/g) || []).length;
assert.equal(cardsIn("비인기 조합"), 1);
assert.equal(cardsIn("통계"), prediction.recommendations.filter((rec) => rec.method === "weighted-statistical-v2").length);
assert.equal(JSON.stringify(api.predictTransitionSet(drawData.draws)), JSON.stringify(liveTransition));

// 제외수 추천: 입력 정리, 범위 검사, 방식별 1세트, 제외수 미포함, 서로 다른 조합.
assert.equal(api.cleanExcludeInput("3, 17a 42ㄱ,-5"), "3,17,42,5");
assert.equal(api.parseExcluded("3,,3,45,").numbers.join(), "3,45");
assert.equal(api.parseExcluded("").numbers.length, 0);
assert.match(api.parseExcluded("0,46,7").error, /0, 46/);
assert.match(api.parseExcluded(Array.from({ length: 39 }, (_, i) => i + 1).join()).error, /38개/);
const { scoring } = prediction.backtest;
const patternRec = prediction.recommendations.find((rec) => rec.method === "walk-forward-backtest-pattern-v1");
assert.ok(Math.abs(api.patternScore(patternRec.numbers, scoring) - scoring.score) < 1e-9, "pattern score differs from Python");
const winners = new Set(drawData.draws.map((draw) => [...draw.numbers].sort((a, b) => a - b).join()));
for (const excludedCount of [0, 6, 20, 38]) {
  const excluded = Array.from({ length: excludedCount }, (_, i) => i + 1);
  for (let run = 0; run < 5; run++) {
    const picked = api.generateExcludedSets(drawData.draws, prediction, excluded);
    assert.equal(picked.map((rec) => rec.method).join(), ["round-transition", "lstm-stateful-ball-weighted-v3",
      "weighted-statistical-v2", "walk-forward-backtest-pattern-v1", "unpopular-prize-v1"].join());
    assert.equal(new Set(picked.map((rec) => rec.numbers.join())).size, 5);
    for (const { method, numbers } of picked) {
      assert.equal(new Set(numbers).size, 6);
      assert.ok(numbers.every((number) => number >= 1 && number <= 45 && !excluded.includes(number)));
      if (method !== "round-transition") assert.ok(!winners.has(numbers.join()));
    }
  }
}
assert.equal(api.generateExcludedSets(drawData.draws, prediction, [])[0].numbers.join(), liveTransition.numbers.join());
assert.equal(api.generateExcludedSets(drawData.draws, null, [1]).length, 2);
api.renderRecommendations({}, { latestRound: current.sourceLatestRound, draws: [{ numbers: [1, 2, 3, 4, 5, 6] }] });
assert.doesNotMatch(panels.get("#recommendPanel").innerHTML, /NaN|undefined/);
assert.match(panels.get("#recommendPanel").innerHTML, /최대 겹침/);
const history = JSON.parse(readFileSync(new URL("../lstm-prediction-history.json", import.meta.url), "utf8"));
api.renderLstmScoreboard(history.entries);
const scoreboard = panels.get("#lstmScorePanel").innerHTML;
assert.doesNotMatch(scoreboard, /NaN|undefined/);
// 회차 전이는 이력에 고정된 번호로 채점하고, 다음 회차 기록은 화면의 예측과 같아야 한다.
const isTransition = (item) => item.method === "round-transition";
const pendingTransition = history.entries.find((entry) => entry.targetRound === liveTransition.targetRound);
const backtestSets = (recs) => recs.filter((r) => r.method.startsWith("walk-forward-backtest"));
assert.deepEqual(backtestSets(pendingTransition.recommendations), backtestSets(current.recommendations));
assert.deepEqual(pendingTransition.recommendations.find(isTransition).numbers, Array.from(liveTransition.numbers));
const transitionScores = history.entries.filter((entry) => entry.result).map((entry) => {
  const index = entry.recommendations.findIndex(isTransition);
  assert.ok(isTransition(entry.result.matches[index]), `round ${entry.targetRound} transition missing`);
  assert.equal(entry.result.matches[index].matchCount,
    entry.recommendations[index].numbers.filter((number) => entry.result.winningNumbers.includes(number)).length);
  return entry.result.matches[index].matchCount;
});
const transitionMean = (transitionScores.reduce((a, b) => a + b, 0) / transitionScores.length).toFixed(2);
assert.match(scoreboard, new RegExp(`회차 전이</span><strong>${transitionMean}</strong><small>${transitionScores.length}세트`));
assert.match(api.renderMethodComparison(prediction), /동일 조건 비교/);

// 기존 JSON과 상태유지 모델 JSON 모두 표시하며 누락/오염 점수는 숨긴다.
data = structuredClone(current);
data.stateful = true;
data.epochs = 100;
data.numberScores = Array(45).fill(0.2);
data.numberScores[0] = 0.99;
data.recommendations[0].method = "lstm-stateful-ball-weighted-v3";
data.comparison = {
  evaluationMode: "chronological-stateful-holdout-v3", testedRounds: 123,
  methods: [{ method: "lstm-stateful-ball-weighted-v3", meanMatches: 0.8 }],
};
prediction = await api.loadLstmPrediction();
api.setPrediction(prediction);
api.renderRecommendations({}, { latestRound: current.sourceLatestRound, draws: [{}] });
const statefulPanel = panels.get("#recommendPanel").innerHTML;
assert.match(statefulPanel, /100에포크/);
assert.match(statefulPanel, /<td>0\.990000<\/td><td>100<\/td>/);
assert.match(statefulPanel, /<td>0\.200000<\/td><td>21<\/td>/);
assert.match(api.renderMethodComparison(prediction), /<th scope="row">LSTM<\/th>/);
assert.doesNotMatch(statefulPanel, /NaN|undefined/);
// 5회 단위 학습 세트는 LSTM 묶음과 섞이지 않고, 학습 마감 회차를 이름으로 표시한다.
data.recommendations[1].method = "lstm-refit-5-v1";
data.refitTrainedThroughRound = 1250;
data.comparison.methods.push({ method: "lstm-refit-5-v1", meanMatches: 0.79 });
prediction = await api.loadLstmPrediction();
api.setPrediction(prediction);
api.renderRecommendations({}, { latestRound: current.sourceLatestRound, draws: [{}] });
const refitGroup = panels.get("#recommendPanel").innerHTML.match(/<h3>LSTM 1250회까지 학습[\s\S]*?<\/section>/)?.[0];
assert.equal((refitGroup?.match(/class="recommendation-card"/g) || []).length,
  data.recommendations.filter((rec) => rec.method.startsWith("lstm-refit")).length);
assert.match(api.renderMethodComparison(prediction), /<th scope="row">LSTM 5회 단위 학습<\/th>/);
data.comparison.calibrationTemperature = 3.25;
data.comparison.refitBrierScore = 0.1162;
data.unpopularBacktest = { testedRounds: 916, correlation: 0.1756, topVsBottomLift: 0.2413, liftCI95: [0.145, 0.3563], evidence: "above-baseline" };
prediction = await api.loadLstmPrediction();
assert.match(api.renderMethodComparison(prediction), /보정 온도 T=3\.25/);
assert.match(api.renderMethodComparison(prediction), /5회 재학습 Brier 0\.116200/);
assert.match(api.renderBacktestMetrics(prediction), /비인기 당첨금 차이 \+24\.1% \(916회\)/);
data.numberScores[1] = null;
assert.equal((await api.loadLstmPrediction()).numberScores, null);
console.log("recommendation render checks passed");
