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
