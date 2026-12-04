import test from "node:test";
import assert from "node:assert/strict";
import { Game, moves } from "../game/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import {
  ACTION_DIM,
  STATE_DIM,
  encodeAction,
  encodeState,
} from "../agents/features.mjs";
import {
  candidates,
  loadNet,
  neuralPolicy,
  qValues,
} from "../agents/neural.mjs";

// A small random network in the JSON format ml/train_dmc.py writes.
function randomNet(seed = 1, hidden = [16, 8]) {
  const r = seeded(seed);
  const b64 = (n) =>
    Buffer.from(
      Float32Array.from({ length: n }, () => (r() - 0.5) * 0.4).buffer,
    ).toString("base64");
  const dims = [STATE_DIM + ACTION_DIM, ...hidden, 1];
  return {
    state_dim: STATE_DIM,
    action_dim: ACTION_DIM,
    layers: dims.slice(1).map((out, i) => ({
      in: dims[i],
      out,
      w: b64(out * dims[i]),
      b: b64(out),
    })),
  };
}

function playWith(policy, seed, level = 2) {
  const g = new Game({ random: seeded(seed), manualTribute: true });
  g.levels = [level, level];
  g.deal();
  while (g.phase === "playing") {
    const p = g.turn;
    const m = policy(g, p);
    if (m) {
      assert.ok(
        moves(g.hands[p], g.level, g.trick?.move).some((x) => x.key === m.key),
        "agent chose an illegal move",
      );
      g.play(
        p,
        m.cards.map((c) => c.id),
        m.key,
      );
    } else g.pass(p);
  }
  return g;
}

test("features have fixed sizes and stay within [0, 1]", () => {
  const g = new Game({ random: seeded(3), manualTribute: true });
  g.levels = [9, 9];
  g.deal();
  for (let i = 0; i < 40 && g.phase === "playing"; i++) {
    const p = g.turn,
      s = encodeState(g, p);
    assert.equal(s.length, STATE_DIM);
    assert.ok(s.every((x) => x >= 0 && x <= 1));
    for (const m of candidates(g, p)) {
      const a = encodeAction(g, p, m);
      assert.equal(a.length, ACTION_DIM);
      assert.ok(a.every((x) => x >= 0 && x <= 1));
    }
    const m = candidates(g, p)[0];
    if (m)
      g.play(
        p,
        m.cards.map((c) => c.id),
        m.key,
      );
    else g.pass(p);
  }
});

test("the learned agent only plays legal moves and finishes hands", () => {
  const policy = neuralPolicy(loadNet(randomNet()));
  for (const [seed, level] of [
    [1, 2],
    [2, 7],
    [3, 14],
  ]) {
    const g = playWith(policy, seed, level);
    assert.ok(["round-over", "game-over"].includes(g.phase));
  }
});

test("the learned agent's state ignores other players' card faces", () => {
  const net = loadNet(randomNet(5));
  const g = new Game({ random: seeded(11), manualTribute: true });
  g.deal();
  const policy = neuralPolicy(net);
  for (let i = 0; i < 12; i++) {
    const p = g.turn;
    const masked = Object.assign(Object.create(Game.prototype), g, {
      hands: g.hands.map((h, j) => (j === p ? h : Array(h.length).fill(null))),
    });
    const s1 = encodeState(g, p),
      s2 = encodeState(masked, p);
    assert.deepEqual([...s1], [...s2]);
    const m = policy(g, p);
    if (m)
      g.play(
        p,
        m.cards.map((c) => c.id),
        m.key,
      );
    else g.pass(p);
  }
});

test("Q-values are the same whichever order actions are scored in", () => {
  const net = loadNet(randomNet(7, [12]));
  const g = new Game({ random: seeded(4), manualTribute: true });
  g.deal();
  const p = g.turn,
    s = encodeState(g, p),
    acts = candidates(g, p).map((m) => encodeAction(g, p, m));
  const q = qValues(net, s, acts),
    qr = qValues(net, s, [...acts].reverse()).reverse();
  q.forEach((x, i) => assert.ok(Math.abs(x - qr[i]) < 1e-6));
});
