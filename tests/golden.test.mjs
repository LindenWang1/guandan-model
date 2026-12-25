// Replays a few committed results and checks that they come out exactly as
// recorded, so a change to how any agent chooses, or how a win is counted,
// fails here even when every move stays legal.
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { loadBelief } from "../agents/belief.mjs";
import { evaluate } from "../agents/matcheval.mjs";
import { ACTION_DIM, STATE_DIM } from "../agents/features2.mjs";
import { PPO_HEADER_BYTES, playMatch, ppoRecords, runActor } from "../agents/matchplay.mjs";
import { makeNetSearch } from "../agents/netsearch.mjs";
import { loadNet2 } from "../agents/neural2.mjs";
import { playDeal, summarize } from "../agents/tournament.mjs";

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
