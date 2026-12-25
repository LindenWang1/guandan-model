// Replays a few committed results and checks that they come out exactly as
// recorded, so a change to how any agent chooses, or how a win is counted,
// fails here even when every move stays legal.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { evaluate } from "../agents/matcheval.mjs";
import { ACTION_DIM, STATE_DIM } from "../agents/features2.mjs";
import { PPO_HEADER_BYTES, runActor } from "../agents/matchplay.mjs";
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
