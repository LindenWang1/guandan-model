// The learned Guandan agent: a small neural network that scores every legal
// move (and passing) and plays the highest-scoring one.
//
// The network predicts Q(state, action): the hand's final result for this
// player's team (levels won or lost, divided by 3) after making that move.
// Weights are trained in Python (ml/train_dmc.py) and saved as JSON; this file
// only runs them, so the agent works in Node and in the browser alike.

import { moves } from "../game/dist/engine.js";
import { _test } from "../game/dist/expert-ai.js";
import {
  ACTION_DIM,
  STATE_DIM,
  encodeAction,
  encodeState,
} from "./features.mjs";

function floats(b64) {
  const bin =
    typeof Buffer !== "undefined"
      ? Buffer.from(b64, "base64")
      : Uint8Array.from(atob(b64), (ch) => ch.charCodeAt(0));
  const bytes = new Uint8Array(bin.length);
  bytes.set(bin);
  return new Float32Array(bytes.buffer);
}

// json: { state_dim, action_dim, layers: [{ in, out, w, b }] }, w row-major
// [out][in] as base64 float32, the format written by ml/train_dmc.py.
export function loadNet(json) {
  if (json.state_dim !== STATE_DIM || json.action_dim !== ACTION_DIM)
    throw Error(
      `Network expects ${json.state_dim}+${json.action_dim} inputs; features give ${STATE_DIM}+${ACTION_DIM}.`,
    );
  const layers = json.layers.map((l) => ({
    in: l.in,
    out: l.out,
    w: floats(l.w),
    b: floats(l.b),
  }));
  // First layer, transposed and split into its state and action parts, so a
  // state is multiplied once per decision and each action only adds its own
  // non-zero inputs.
  const first = layers[0],
    h = first.out;
  const ws = new Float32Array(STATE_DIM * h),
    wa = new Float32Array(ACTION_DIM * h);
  for (let j = 0; j < h; j++)
    for (let i = 0; i < first.in; i++) {
      const v = first.w[j * first.in + i];
      if (i < STATE_DIM) ws[i * h + j] = v;
      else wa[(i - STATE_DIM) * h + j] = v;
    }
  const width = Math.max(...layers.map((l) => l.out));
  return {
    meta: json.meta || {},
    h,
    ws,
    wa,
    b1: first.b,
    rest: layers.slice(1),
    bufA: new Float32Array(width),
    bufB: new Float32Array(width),
    zState: new Float32Array(h),
  };
}

function addRows(w, x, h, z) {
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (v === 0) continue;
    const row = i * h;
    for (let j = 0; j < h; j++) z[j] += v * w[row + j];
  }
}

// Q-values for one state and a list of encoded actions.
export function qValues(net, s, actions) {
  const { h, zState } = net;
  zState.set(net.b1);
  addRows(net.ws, s, h, zState);
  return actions.map((a) => {
    let x = net.bufA;
    x.set(zState);
    addRows(net.wa, a, h, x);
    for (let j = 0; j < h; j++) if (x[j] < 0) x[j] = 0;
    let n = h;
    for (let k = 0; k < net.rest.length; k++) {
      const L = net.rest[k],
        y = x === net.bufA ? net.bufB : net.bufA,
        last = k === net.rest.length - 1;
      for (let j = 0; j < L.out; j++) {
        let sum = L.b[j];
        const row = j * L.in;
        for (let i = 0; i < n; i++) sum += L.w[row + i] * x[i];
        y[j] = last || sum > 0 ? sum : 0;
      }
      x = y;
      n = L.out;
    }
    return x[0];
  });
}

// The candidate moves the agent chooses among. A move that empties the hand is
// always taken, the same rule every built-in AI level follows.
export function candidates(g, p) {
  const options = moves(g.hands[p], g.level, g.trick?.move);
  const finish = options.find((m) => m.cards.length === g.hands[p].length);
  if (finish) return [finish];
  if (g.trick) options.push(null);
  return options;
}

// A policy (game, seat) => move | null for game/ai/arena.mjs and agents/tournament.mjs.
// epsilon: chance of a random move (exploration during training).
// record: if given, each real choice is pushed as { p, s, a } for training.
// takeover: when the partner is winning the trick, pass unless the network
//   expects the best play to gain more than this many levels per hand over
//   passing. Infinity always lets the partner keep the trick (the rule every
//   built-in level follows); undefined leaves the choice to the network alone.
// takeoverPlays: when the partner is winning the trick, only consider taking
//   over with a play that leaves the hand able to finish in this many more
//   plays (counted by Expert's hand planner); otherwise pass. The network
//   chooses between passing and those plays.
// takeoverNoBomb: with takeoverPlays, never take over with a bomb unless it
//   empties the hand.
// partnerPass: the same as takeover = Infinity.
// trace: if given, each choice the network makes (not a random move) is pushed
//   as { cards, predicted }: the cards in hand before the move and the
//   network's predicted result of the chosen move, in levels per hand.
// The fewest plays that empty the hand left after playing m.
export const isBomb = (m) => /bomb|Straight flush/i.test(m.type ?? m.key ?? "");
export const PLAYS_ONLY = { play: 1, bombKeep: 0, control: 0, spareWild: 0 };
export function playsLeft(g, p, m) {
  const used = new Set(m.cards.map((c) => c.id));
  return _test.planScore(
    g.hands[p].filter((c) => !used.has(c.id)),
    g.level,
    PLAYS_ONLY,
  );
}

export function neuralPolicy(
  net,
  {
    epsilon = 0,
    random = Math.random,
    record = null,
    partnerPass = false,
    takeover = partnerPass ? Infinity : undefined,
    takeoverPlays,
    takeoverNoBomb = false,
    trace = null,
  } = {},
) {
  const s = new Float32Array(STATE_DIM);
  const policy = (g, p) => {
    let cands = candidates(g, p);
    const partnerWinning =
      takeover !== undefined &&
      g.trick &&
      g.trick.player % 2 === p % 2 &&
      cands.length > 1;
    if (
      takeoverPlays !== undefined &&
      g.trick &&
      g.trick.player % 2 === p % 2 &&
      cands.length > 1
    )
      cands = cands.filter(
        (m) =>
          m === null ||
          (playsLeft(g, p, m) <= takeoverPlays &&
            !(
              takeoverNoBomb &&
              isBomb(m) &&
              m.cards.length < g.hands[p].length
            )),
      );
    if (partnerWinning && takeover === Infinity) cands = [null];
    if (cands.length <= 1) return cands[0] ?? null;
    encodeState(g, p, s);
    const acts = cands.map((m) => encodeAction(g, p, m));
    let pick;
    if (epsilon > 0 && random() < epsilon)
      pick = Math.floor(random() * cands.length);
    else {
      const q = qValues(net, s, acts);
      pick = 0;
      for (let i = 1; i < q.length; i++) if (q[i] > q[pick]) pick = i;
      if (partnerWinning && cands[pick] !== null) {
        // Q is in units of levels / 3 (the training target is delta / 3).
        const pass = cands.indexOf(null);
        if (q[pick] - q[pass] <= takeover / 3) pick = pass;
      }
      if (trace) trace.push({ cards: g.hands[p].length, predicted: 3 * q[pick] });
    }
    if (record) record.push({ p, s: Float32Array.from(s), a: acts[pick] });
    return cands[pick];
  };
  policy.label = "neural";
  return policy;
}
