import test from "node:test";
import assert from "node:assert/strict";
import { match } from "../game/ai/arena.mjs";
import { playDeal, summarize, t95 } from "../agents/tournament.mjs";

test("the tournament reproduces game/ai/arena.mjs for built-in levels", () => {
  const arena = match("hard", "normal", 20, 1);
  const rows = Array.from({ length: 20 }, (_, i) =>
    playDeal(1 + i, "hard", "normal"),
  );
  const s = summarize(rows, "hard", "normal");
  assert.equal(s.winRate, arena.winRate);
  assert.ok(Math.abs(s.netLevelsPerHand - arena.pointsPerHand) < 1e-9);
  assert.ok(s.netLevelsCI[0] < s.netLevelsPerHand);
});

test("95% t critical values match statistical tables", () => {
  const table = {
    1: 12.7062,
    5: 2.5706,
    10: 2.2281,
    30: 2.0423,
    99: 1.9842,
    499: 1.9647,
  };
  for (const [df, t] of Object.entries(table))
    assert.ok(Math.abs(t95(Number(df)) - t) < 1e-3, `df ${df}`);
});

test("logging a network's predictions does not change its moves", () => {
  const net = "neural-pass:models/selfplay-phase3.json";
  for (const deal of [1, 2, 3]) {
    const plain = playDeal(deal, net, "hard");
    const traced = playDeal(deal, net, "hard", "2", true);
    assert.deepEqual(
      traced.hands.map(({ predictions, ...h }) => h),
      plain.hands,
    );
    for (const h of traced.hands) {
      assert.ok(h.predictions.length > 0);
      for (const t of h.predictions) {
        assert.ok(t.cards >= 1 && t.cards <= 27);
        assert.ok(Number.isFinite(t.predicted));
      }
    }
  }
});
