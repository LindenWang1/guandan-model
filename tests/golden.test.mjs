// Replays a few committed results and checks that they come out exactly as
// recorded, so a change to how any agent chooses, or how a win is counted,
// fails here even when every move stays legal.
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { loadBelief } from "../agents/belief.mjs";
import { evaluate, evaluateJobs, makeMatchAgent } from "../agents/matcheval.mjs";
import { ACTION_DIM, STATE_DIM } from "../agents/features2.mjs";
import { PPO_HEADER_BYTES, playMatch, ppoRecords, runActor } from "../agents/matchplay.mjs";
import { makeNetSearch } from "../agents/netsearch.mjs";
import { loadNet2 } from "../agents/neural2.mjs";
import { duel } from "../agents/duel.mjs";
import { makeAgent, playDeal, summarize } from "../agents/tournament.mjs";

const json = (path) => JSON.parse(readFileSync(path, "utf8"));
const plain = (row) => ({
  ...row,
  hands: row.hands.map(({ searchStats, ...h }) => h),
});

for (const [path, count] of [
  ["results/final/Search_vs_Expert_level-2.json", 3],
  ["results/phase6/confirm/Self-play-6_vs_Hard_level-2.json", 6],
  ["results/phase2/takeover/takeover-0.3_vs_hard.json", 6],
])
  test(`golden: ${path} replays its first ${count} deals and its summary`, () => {
    const { summary: s, rows } = json(path);
    for (const row of rows.slice(0, count))
      assert.deepEqual(plain(playDeal(row.deal, s.a, s.b, s.levels)), plain(row));
    const again = summarize(rows, s.a, s.b);
    for (const k of ["winRate", "netLevelsPerHand"]) assert.ok(Math.abs(again[k] - s[k]) < 1e-9, k);
    for (const k of ["winRateCI", "netLevelsCI"])
      again[k].forEach((x, i) => assert.ok(Math.abs(x - s[k][i]) < 1e-6, k));
  });

test("golden: whole matches of the step 4 network replay as recorded", () => {
  const d = json("results/match/ppo2-vs-expert.json");
  const again = evaluate(d.a, d.b, { matches: 3, first: d.first, ruleset: d.ruleset, maxHands: d.maxHands });
  assert.deepEqual(again.rows, d.rows.slice(0, 6));
});

test("PPO records: the winning team's choices carry +1 and the losers' -1", () => {
  const { summary, data } = runActor({ weights: "models/match/ppo2.json", matches: 1, seed: 77, temperature: 0.1 });
  const winner = summary.team0Wins === 1 ? 0 : 1;
  assert.equal(summary.draws, 0);
  for (let o = 0; o < data.length; ) {
    const n = data.readUInt16LE(o),
      team = data[o + 9];
    assert.equal(data.readFloatLE(o + 15), team === winner ? 1 : -1);
    o += PPO_HEADER_BYTES + STATE_DIM + n * ACTION_DIM;
  }
});

test("golden: the network search's choices over three hands of a match", () => {
  // The digest is of the choices made by the code of commit 95e7023, whose
  // settings are those of the step 6 results but for searching only at 8 cards
  // or fewer, to keep the test short. It searches 17 choices and switches 2.
  const search = makeNetSearch(
    loadNet2(json("models/match/ppo2.json")),
    loadBelief(json("models/match/belief.json")),
    { budget: 600, maxCards: 8 },
  );
  const digest = createHash("sha256");
  const seat = {
    ...search,
    play: (g, p) => {
      const m = search.play(g, p);
      digest.update(m ? m.cards.map((c) => c.id).join() + "|" + m.key : "pass");
      return m;
    },
  };
  playMatch(990000001, [seat, seat], { maxHands: 3 });
  assert.equal(search.stats.switched, 2);
  assert.equal(digest.digest("hex"), "a314fa95164a12e0acd42fa2d7c11706dab5a715e4c0dfa1cc3b92b4fcd088ba");
});

// The same for the agents of ml/DEEP.md and for endgame search 2: whole hands
// and the cards handed back between them, as chosen by the code of commit
// 1029188, which played the published matches. The searches look at fewer
// deals than those did, to keep the test short.
const DEEP = "deep:weights=models/deep/weights.json",
  FEW = "worlds=32,first=8,deals=256";
for (const [name, spec, maxHands, back, switched, expected] of [
  ["the tuned Expert", `${DEEP},worlds=0`, 3, 4, 0, "dcab1774009d30a838ad62da0c409f4dc731fef7e1b2e56823e4acc2f7bbb501"],
  ["the refined Expert", `${DEEP},net=models/deep/refiner.json,worlds=0`, 3, 4, 0, "5b121ecc8eff3308318431b4845a3d97b9fa8b21e6273125fc0495baa905de7d"],
  ["the deep search", `${DEEP},belief=models/deep/belief.json,${FEW}`, 2, 2, 5, "ded6f320942f45abe83f71b9663ce9108bbd5cda1061c4c0e6caf78be8ee3f2e"],
  ["the refined search", `${DEEP},net=models/deep/refiner.json,belief=models/deep/belief-refined.json,candidates=8,${FEW}`, 2, 2, 4,
    "5be124e4b726cae664db0610c6a5358df275240fc46ae0394fb0c0ff31e293e6"],
  ["endgame search 2", "search:sampler=learned,belief=models/match/belief.json,z=1,margin=0,maxCards=20,returns=planned,worlds=12", 2, 1, 11,
    "4b2cb182ac672d2ad8719bbc53969b5343b00f3b363a7a4ede222b045e213436"],
])
  test(`golden: the choices of ${name} over ${maxHands} hands of a match`, () => {
    const agent = makeMatchAgent(spec),
      digest = createHash("sha256");
    let returns = 0;
    const seat = {
      ...agent,
      play: (g, p) => {
        const m = agent.play(g, p);
        digest.update(m ? m.cards.map((c) => c.id).join() + "|" + m.key : "pass");
        return m;
      },
      returnChoice: (...at) => {
        const c = agent.returnChoice(...at);
        returns++;
        digest.update("return " + c.id);
        return c;
      },
    };
    playMatch(990000002, [seat, seat], { maxHands });
    assert.deepEqual([returns, agent.play.stats.switched], [back, switched]);
    assert.equal(digest.digest("hex"), expected);
  });

test("a duel comes out the same every time, with the Easy level too", () => {
  const net = ({ nets }) => nets;
  for (const deal of [5, 6, 7]) assert.deepEqual(net(duel(deal, "easy", "hard")), net(duel(deal, "easy", "hard")));
});

test("matches are split over processes only for agents whose choices that cannot change", async () => {
  for (const spec of ["deep", `${DEEP},belief=models/deep/belief.json`, "search", "search:worlds=8"])
    await assert.rejects(evaluateJobs(spec, "hard", { matches: 2, jobs: 2 }), /--jobs/);
  const settings = { matches: 2, first: 990000100, maxHands: 2 };
  const [one, two] = [evaluate(`${DEEP},worlds=0`, "expert", settings), await evaluateJobs(`${DEEP},worlds=0`, "expert", { ...settings, jobs: 2 })];
  assert.deepEqual(two.rows, one.rows);
});

test("deep search refuses settings it cannot play with", () => {
  for (const [option, said] of [["worlds=5000", /worlds/], ["deals=20000", /deals/], ["first=0", /first/], ["base=hard", /base/],
    ["utility=win", /utility/], ["returns=best", /returns/], ["world=8", /Unknown/]])
    assert.throws(() => makeAgent(`deep:${option}`, 1), said, option);
});

test("DMC records: hand and match results carry the chooser's sign", () => {
  const { summary, data } = runActor({ weights: "models/match/ppo2.json", matches: 1, seed: 78, epsilon: 0 });
  const size = data.length / summary.samples,
    match = STATE_DIM + ACTION_DIM + 1 + 4;
  assert.ok(Number.isInteger(size));
  // The last choice of the match is made in its last hand, which its winner won.
  const at = (k, o) => data.readFloatLE(k * size + o);
  const last = summary.samples - 1;
  assert.equal(Math.sign(at(last, match - 4)), Math.sign(at(last, match)));
  const signs = new Set(Array.from({ length: summary.samples }, (_, k) => at(k, match)));
  assert.deepEqual([...signs].sort(), [-1, 1]);
});

test("a hand's result is not lost when a team had no choice in it", () => {
  const choice = (p) => ({ p, kind: 0, s: new Float32Array(STATE_DIM), acts: [new Float32Array(ACTION_DIM), new Float32Array(ACTION_DIM)], pick: 0, logp: 0 });
  // Hand 1: both teams choose. Hand 2: only team 1 does.
  const data = ppoRecords(
    [choice(0), choice(1), choice(1)],
    [{ start: 0, end: 2, value: [1, -1] }, { start: 2, end: 3, value: [0.5, -0.5] }],
    { winner: 0 },
    0,
  );
  const size = data.length / 3;
  assert.deepEqual([0, 1, 2].map((k) => data.readFloatLE(k * size + 11)), [1.5, -1, -0.5]);
});
