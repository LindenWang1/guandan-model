// Deep search: the search of agents/search.mjs with the rollouts compiled
// (agents/kernel/rollout.c), which makes room for many more sampled deals and
// for every sensible move as a candidate, from the first card of the hand.
//
// At each real choice it
//   1. lists Expert's pick and `candidates` more: passing when there is a trick
//      to beat, and the moves that leave the best-planned hands (or, with
//      `net`, the network's next choices, passing among them);
//   2. deals the hidden cards `deals` times from the hand-guessing model
//      (agents/belief.mjs), weighs each deal by how well it explains what the
//      other three have played and passed on so far, and draws the search's
//      deals by that weight;
//   3. plays every candidate out in the same `first` deals, Expert with
//      `weights` in all four seats;
//   4. keeps the better half of the candidates and doubles the deals, until
//      two are left or `worlds` deals are reached (sequential halving), so
//      most of the work goes to the moves that matter;
//   5. plays the best, or Expert's pick unless the best is ahead by more than
//      `margin` levels and `z` standard errors on the deals they share.
// It uses no network of DanZero's and no one's real cards but its own.

import { moves } from "../fast/dist/engine.js";
import { DEFAULT_WEIGHTS } from "../fast/dist/expert-ai.js";
import { beliefProbs, constraints } from "./belief.mjs";
import { MAX_CANDIDATES, MAX_DEALS, MAX_WORLDS, events, loadRollout } from "./kernel/rollout.mjs";
import { handValues } from "./matchvalue.mjs";
import { plannedReturn } from "./search.mjs";

export const DEFAULT_DEEP = Object.freeze({
  worlds: 128, // sampled deals for the last candidates
  first: 32, // ...and for all of them
  candidates: 20, // choices examined besides Expert's pick, passing among them
  margin: 0,
  z: 2,
  maxCards: 27, // search only when holding this many cards or fewer
  belief: null, // a hand-guessing model from loadBelief; none deals evenly
  deals: 1024, // deals weighed by the plays so far, for the search to draw from; 0: none
  heat: 10, // how loosely the others are taken to follow the weights, in points of a move's score
  doubt: 0.1, // ...and the chance of a play that the weights do not explain
  least: 128, // the fewest deals the weights may be worth: below it they are evened out
  net: null, // a small network over Expert's score (ml/train_refiner.py), in all four seats; its choices are then the candidates
  weights: null, // Expert's scoring numbers in the rollouts (default: its own)
  base: "expert", // the pick to beat: "expert" or "none" (the best mean wins)
  returns: "planned", // the card handed back after a tribute: "planned" or "weakest"
  utility: "match", // what a result is worth: "match" (agents/matchvalue.mjs) or "levels"
});

const LEVELS = [-3, -2, -1, 0, 1, 2, 3];
let shared; // one compiled instance serves every agent of the process
// Without a model each hidden card goes to a seat by its room alone, which the
// compiled sampler approximates: two copies are twice as likely to be split.
const EVEN = Array.from({ length: 54 }, () => [1, 1, 1, 2, 2, 2]);

export function makeDeepSearch(options = {}, random = Math.random) {
  const cfg = { ...DEFAULT_DEEP, ...options };
  if (!(cfg.worlds >= 0 && cfg.worlds <= MAX_WORLDS)) throw Error(`worlds: 0 to ${MAX_WORLDS} deals`);
  if (!(cfg.deals >= 0 && cfg.deals <= MAX_DEALS)) throw Error(`deals: 0 to ${MAX_DEALS}`);
  if (!(cfg.first >= 1)) throw Error("first: at least 1 deal");
  for (const [k, known] of Object.entries({ base: ["expert", "none"], utility: ["match", "levels"], returns: ["planned", "weakest"] }))
    if (!known.includes(cfg[k])) throw Error(`${k}: ${known.join(" or ")}`);
  if (cfg.net && !Array.isArray(cfg.net.net)) throw Error("Not a network file of ml/train_refiner.py");
  const W = cfg.weights ?? DEFAULT_WEIGHTS;
  const stats = { decisions: 0, searched: 0, switched: 0, rollouts: 0, worth: 0 };
  const policy = (g, p) => {
    stats.decisions++;
    const hand = g.hands[p],
      options = moves(hand, g.level, g.trick?.move);
    if (!options.length) return null;
    const finish = options.find((m) => m.cards.length === hand.length);
    if (finish) return finish;
    const k = (shared ??= loadRollout());
    if (k.current !== W || k.currentNet !== cfg.net) {
      k.setWeights((k.current = W));
      k.setNets((k.currentNet = cfg.net)?.net ?? null);
    }
    const cons = constraints(g, p, { tributeTop: true }),
      searching = hand.length <= cfg.maxCards && cfg.worlds > 0;
    const past = cfg.net || (searching && cfg.deals > 0) ? events(g) : [];
    k.setPosition(g, g.hands.map((h, q) => (q === p ? h : null)));
    k.setHistory(past);
    k.setBelief(cons, cfg.belief && searching ? beliefProbs(cfg.belief, g, p) : EVEN);
    const { index, planned, liked } = k.pick();
    if (planned.length !== options.length) throw Error("The compiled moves differ from the engine's.");
    const own = index < 0 ? null : options[index];
    if (!searching) return own;
    // The base pick first, then the network's next choices, or without one the
    // best-planned moves and passing. Moves of the same cards (a straight and
    // the same straight as a flush) both count.
    const order = Array.from(planned.keys()).sort((a, b) => planned[a] - planned[b] || a - b),
      list = [own];
    if (liked.length) order.splice(0, order.length, ...liked.map((x) => x.index));
    else if (g.trick && own) list.push(null);
    for (const i of order) {
      if (list.length >= Math.min(cfg.candidates + 1, MAX_CANDIDATES)) break;
      if (i !== index) list.push(i < 0 ? null : options[i]);
    }
    if (list.length === 1) return own;
    stats.searched++;
    k.setCandidates(list);
    const seed = Math.floor(random() * 2 ** 31), R = k.results;
    if (cfg.deals > 0 && past.length) stats.worth += k.infer(cfg.deals, cfg.worlds, seed, cfg.heat, cfg.doubt, cfg.least);
    else k.plainDeals();
    const U = cfg.utility === "match" ? handValues(g, p % 2) : LEVELS;
    const sums = new Float64Array(list.length);
    let alive = list.map((_, i) => i), from = 0, to = Math.min(cfg.first, cfg.worlds);
    for (;;) {
      k.search(from, to, alive, seed);
      stats.rollouts += (to - from) * alive.length;
      for (const c of alive) for (let w = from; w < to; w++) sums[c] += U[R[c * MAX_WORLDS + w] + 3];
      if (to >= cfg.worlds) break;
      // Expert's pick stays to the end: the last comparison is against it.
      alive.sort((a, b) => sums[b] - sums[a]);
      const keep = Math.max(2, alive.length >> 1);
      alive = alive.filter((c, i) => i < keep || (c === 0 && cfg.base === "expert"));
      from = to;
      to = Math.min(cfg.worlds, to * 2);
    }
    let best = alive[0];
    for (const c of alive) if (sums[c] > sums[best]) best = c;
    if (cfg.base === "expert" && best !== 0) {
      let sq = 0;
      for (let w = 0; w < to; w++) sq += (U[R[best * MAX_WORLDS + w] + 3] - U[R[w] + 3]) ** 2;
      const mean = (sums[best] - sums[0]) / to,
        se = Math.sqrt(Math.max(0, sq / to - mean * mean) / Math.max(1, to - 1));
      if (mean <= cfg.margin || mean <= cfg.z * se) best = 0;
    }
    if (best !== 0) stats.switched++;
    return list[best];
  };
  policy.label = "deep";
  if (cfg.returns === "planned") policy.returnChoice = plannedReturn;
  policy.stats = stats;
  return policy;
}
