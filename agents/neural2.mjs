// The learned agent for whole matches (features version 2).
//
// One network scores every choice a player makes in a match:
//   - each play, and passing (the candidates of agents/neural.mjs);
//   - which card to pay as tribute when several tie for highest;
//   - which card to hand back after receiving tribute.
// It predicts the same quantity for all three, so they are comparable: the
// result the team can expect from here (see ml/train_match.py for the target).
//
// makeAgent2(net, options) returns { play, tributeChoice, returnChoice }:
// play is a (game, seat) => move | null policy, the other two plug into
// rules/competition.mjs's CompetitionGame.
//
// Weights are JSON in the format of ml/dmc.py with "features": 2.

import { sorted } from "../fast/dist/engine.js";
import { ACTION_DIM, STATE_DIM, encodeAction2, encodeCardChoice, encodeState2 } from "./features2.mjs";
import { candidates, loadNet, qValuesBatch as qValues } from "./neural.mjs";

export const KIND = Object.freeze({ play: 0, return: 1, tribute: 2 });

// A network may carry a second one, "proposal", with "top_k": then the
// proposal network picks its top_k options at each choice and this network
// chooses among them (the PPO stage, as in DanZero+). Both are loaded.
export function loadNet2(json) {
  if (json.features !== 2) throw Error("Not a version 2 network (features: 2 missing).");
  const net = loadNet(json, { stateDim: STATE_DIM, actionDim: ACTION_DIM });
  net.partnerPass = json.partner_pass === true;
  if (json.proposal) {
    if (!(json.top_k >= 1)) throw Error("A proposal network needs top_k of 1 or more.");
    net.proposal = loadNet2(json.proposal);
    net.topK = json.top_k;
  }
  return net;
}

// The indices of the k highest scores, highest first (ties: lower index).
export function topIndices(q, k) {
  return q
    .map((x, i) => [x, i])
    .sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .slice(0, k)
    .map(([, i]) => i);
}

// A network saved with "partner_pass": true was trained with the rule of the
// published agent (neural-pass) and every built-in level: when the partner is
// winning the trick, pass. It plays with that rule wherever it is loaded.
//
// epsilon: chance of a uniformly random choice (exploration in training).
// temperature: if given, choose at random with probability proportional to
//   exp(score / temperature) instead of taking the best score (the policy of
//   the PPO stage, ml/train_ppo.py).
// record: if given, each real choice is pushed as { p, kind, s, a }, and with
//   a temperature also { acts, pick, logp }: every option's encoding, the
//   index chosen and the log-probability of choosing it.
// partnerPass: the rule above; by default the network's own setting.
// Choices with one option are not choices and are not recorded; nor is a pass
// the rule makes.
export function makeAgent2(
  net,
  { epsilon = 0, temperature = null, random = Math.random, record = null, partnerPass = net.partnerPass === true } = {},
) {
  const s = new Float32Array(STATE_DIM);
  const choose = (g, p, kind, options, encode) => {
    if (options.length <= 1) return options[0] ?? null;
    encodeState2(g, p, s);
    let acts = options.map(encode);
    if (net.proposal && options.length > net.topK) {
      const keep = topIndices(qValues(net.proposal, s, acts), net.topK);
      options = keep.map((i) => options[i]);
      acts = keep.map((i) => acts[i]);
      if (options.length === 1) return options[0];
    }
    let pick,
      logp = 0;
    if (temperature) {
      const q = qValues(net, s, acts),
        top = Math.max(...q),
        w = q.map((x) => Math.exp((x - top) / temperature)),
        total = w.reduce((x, y) => x + y, 0);
      let u = random() * total;
      pick = 0;
      while (pick < w.length - 1 && u >= w[pick]) u -= w[pick++];
      logp = Math.log(w[pick] / total);
    } else if (epsilon > 0 && random() < epsilon) pick = Math.floor(random() * options.length);
    else {
      const q = qValues(net, s, acts);
      pick = 0;
      for (let i = 1; i < q.length; i++) if (q[i] > q[pick]) pick = i;
    }
    if (record)
      record.push(
        temperature
          ? { p, kind, s: Float32Array.from(s), a: acts[pick], acts, pick, logp }
          : { p, kind, s: Float32Array.from(s), a: acts[pick] },
      );
    return options[pick];
  };
  const play = (g, p) => {
    const cands = candidates(g, p);
    if (partnerPass && g.trick && g.trick.player % 2 === p % 2 && cands.length > 1) return null;
    return choose(g, p, KIND.play, cands, (m) => encodeAction2(g, p, m));
  };
  play.label = "neural2";
  // Tied tribute cards differ only in suit; returnable cards in hand order.
  const tributeChoice = (g, p, options) =>
    choose(g, p, KIND.tribute, distinct(options), (c) => encodeCardChoice(g, p, c, "tribute"));
  const returnChoice = (g, p, options) =>
    choose(g, p, KIND.return, distinct(sorted(options, g.level)), (c) => encodeCardChoice(g, p, c, "return"));
  return { play, tributeChoice, returnChoice };
}

// Two cards of the same rank and suit are interchangeable; keep the first.
function distinct(cards) {
  const seen = new Set();
  return cards.filter((c) => {
    const k = `${c.r}|${c.s}`;
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
}
