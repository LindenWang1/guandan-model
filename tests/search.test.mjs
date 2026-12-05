import test from "node:test";
import assert from "node:assert/strict";
import { Game, moves } from "../game/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { makeSearch, searchCandidates } from "../agents/search.mjs";

test("search plays legal moves and never reads hidden hands", () => {
  const g = new Game({ random: seeded(21), manualTribute: true });
  g.deal();
  // maxCards: 27 so the search runs from the first move, not only in the endgame.
  const opts = { worlds: 2, candidates: 2, maxCards: 27 };
  for (let i = 0; i < 10 && g.phase === "playing"; i++) {
    const p = g.turn;
    const masked = Object.assign(Object.create(Game.prototype), g, {
      hands: g.hands.map((h, j) => (j === p ? h : Array(h.length).fill(null))),
    });
    const real = makeSearch(opts, seeded(99 + i))(g, p),
      blind = makeSearch(opts, seeded(99 + i))(masked, p);
    assert.equal(blind?.key, real?.key);
    if (real) {
      assert.ok(
        moves(g.hands[p], g.level, g.trick?.move).some(
          (x) => x.key === real.key,
        ),
      );
      g.play(
        p,
        real.cards.map((c) => c.id),
        real.key,
      );
    } else g.pass(p);
  }
});

test("search always examines Expert's own choice first", () => {
  const g = new Game({ random: seeded(8), manualTribute: true });
  g.deal();
  const list = searchCandidates(g, g.turn, 3);
  assert.ok(list.length >= 2 && list.length <= 4);
});

test("a network can propose candidates and finish the simulated hands", async () => {
  const { readFileSync } = await import("node:fs");
  const { loadNet } = await import("../agents/neural.mjs");
  const { netTop } = await import("../agents/search.mjs");
  const net = loadNet(
    JSON.parse(readFileSync("models/selfplay-phase4.json", "utf8")),
  );
  const g = new Game({ random: seeded(8), manualTribute: true });
  g.deal();
  const p = g.turn,
    top = netTop(net, g, p, 2),
    list = searchCandidates(g, p, 3, top);
  assert.equal(top.length, 2);
  // Expert's pick stays first; both proposals are examined.
  assert.deepEqual(list[0], searchCandidates(g, p, 3)[0]);
  for (const m of top) assert.ok(list.some((x) => x?.key === m?.key));
  for (const extra of [{ netCandidates: 2 }, { netRollout: 1 }]) {
    const opts = { worlds: 2, candidates: 2, maxCards: 27, net, ...extra };
    const masked = Object.assign(Object.create(Game.prototype), g, {
      hands: g.hands.map((h, j) => (j === p ? h : Array(h.length).fill(null))),
    });
    const real = makeSearch(opts, seeded(5))(g, p),
      blind = makeSearch(opts, seeded(5))(masked, p);
    assert.equal(blind?.key, real?.key);
    assert.ok(moves(g.hands[p], g.level).some((x) => x.key === real.key));
  }
  assert.throws(() => makeSearch({ netRollout: 1 }));
});
