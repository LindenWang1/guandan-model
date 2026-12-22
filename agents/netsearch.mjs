// Search on top of the whole-match network (step 5).
//
// At each real play choice the network (agents/neural2.mjs) would make, this
// agent
//   1. lists candidates: the network's own pick first, then the next moves
//      in the network's proposal ranking, up to `candidates` moves, and
//      passing when it is allowed and not already listed (with `pass`);
//   2. samples possible deals of the hidden cards: from the hand-guessing
//      model (`sampler: "learned"`, agents/belief.mjs) or uniformly
//      (`"uniform"`), both keeping every fact the player knows for certain;
//   3. in each sampled deal plays every candidate and finishes the hand with
//      the network in all four seats (it never reads the real hidden hands);
//   4. scores each candidate by the hand's change in the team's lead in
//      levels (handValue of agents/matchplay.mjs, which counts the Ace stage
//      correctly), paired across candidates on the same sampled deals.
// It keeps the network's pick unless another candidate is ahead by more
// than `margin` and by more than `z` standard errors of the paired
// difference, the guard of agents/search.mjs against picking the luckiest of
// several noisy estimates.
//
// The budget is counted in simulated moves, not seconds (`budget`): sampled
// deals are added until the rollouts have used that many moves, at most
// `maxWorlds` deals. If the first deal shows that `minWorlds` deals would not
// fit the budget (early in a long hand), or the budget runs out before
// `minWorlds` deals, the few results are not trusted and the network's pick
// stands, so a move never takes much more than the budget plus one deal. The same
// position always gets the same search, and results reproduce exactly from
// their seeds; the time it takes is measured and reported (stats).
//
// It searches only when it holds `maxCards` cards or fewer, never when the
// network's pass rule applies (partner winning the trick: pass), and never
// for one legal option. Tribute and return cards are the network's choices.
//
// Randomness comes from a stream seeded by the position itself (the match
// state, the seat and its cards) and `seed`, so a decision does not depend on
// which matches were played before it, and a run split over processes gives
// the same moves as one run.

import { seeded } from "../game/ai/arena.mjs";
import { beliefProbs, constraints, loadBelief, sampleLearned, sampleUniform } from "./belief.mjs";
import { STATE_DIM, encodeAction2, encodeState2 } from "./features2.mjs";
import { handValue } from "./matchplay.mjs";
import { candidates as legalOptions, qValuesBatch as qValues } from "./neural.mjs";
import { loadNet2, makeAgent2, topIndices } from "./neural2.mjs";

export const DEFAULT_NETSEARCH = Object.freeze({
  sampler: "learned", // "learned" or "uniform"
  budget: 200, // simulated moves per searched decision
  minWorlds: 4,
  maxWorlds: 64,
  candidates: 3, // moves compared, the network's pick included
  pass: 1, // 1: also compare passing when it is allowed
  margin: 0, // levels / 3 per hand another move must gain
  z: 1, // ...and this many standard errors of the paired difference
  maxCards: 27, // search only with this many cards or fewer in hand
  seed: 0,
  // When the first deal shows that minWorlds deals would cost more than this
  // many simulated moves, the network's pick stands; 0 means the budget
  // itself. budget=1200,gate=600 applies budget 600's test to the first deal
  // (so the early choices of a long hand stay unsearched, as at 600) and
  // spends up to 1,200 moves on the choices it does search.
  gate: 0,
});

// A playable copy of the game with the given hands and no logging. Keeps the
// game's own class, so a hand ends under the same rules (CompetitionGame).
export function simulation(g, hands) {
  const s = Object.create(Object.getPrototypeOf(g));
  Object.assign(s, g);
  s.hands = hands.map((h) => h.slice());
  s.order = g.order.slice();
  s.playedCards = g.playedCards.slice();
  s.lastMoves = g.lastMoves.slice();
  s.finishMoves = g.finishMoves.slice();
  s.levels = g.levels.slice();
  s.failures = g.failures.slice();
  s.history = [];
  s.log = () => {};
  return s;
}

const keyOf = (m) =>
  m
    ? m.key +
      "|" +
      m.cards
        .map((c) => c.id)
        .sort()
        .join()
    : "pass";

// 32-bit FNV-1a of a string.
function hash(str, h = 0x811c9dc5) {
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

export function positionSeed(g, p, seed = 0) {
  const own = g.hands[p].map((c) => c.id).join(",");
  const plays = g.playedCards.length;
  return hash(`${seed}|${g.round}|${g.levels}|${g.declarer}|${p}|${plays}|${g.turn}|${own}`);
}

// The network's ranking of options, as makeAgent2 makes its choice: the
// proposal network keeps its top_k, and this network picks the best of them.
// Returns the options ordered: the network's pick first, then the others by
// the proposal network's score (or this network's, without a proposal).
export function netRanking(net, g, p, options, s = new Float32Array(STATE_DIM)) {
  encodeState2(g, p, s);
  const acts = options.map((m) => encodeAction2(g, p, m));
  const ranker = net.proposal ?? net;
  const order = topIndices(qValues(ranker, s, acts), options.length);
  // As makeAgent2: a cut list in the proposal's order, otherwise all options
  // in their own order (so ties go the same way).
  const keep = net.proposal && options.length > net.topK ? order.slice(0, net.topK) : options.map((_, i) => i);
  let pick = keep[0];
  if (keep.length > 1) {
    const q = qValues(
      net,
      s,
      keep.map((i) => acts[i]),
    );
    let best = 0;
    for (let i = 1; i < q.length; i++) if (q[i] > q[best]) best = i;
    pick = keep[best];
  }
  return [pick, ...order.filter((i) => i !== pick)].map((i) => options[i]);
}

// Returns { play, tributeChoice, returnChoice } with search in play.
// net: from loadNet2; belief: from loadBelief (needed for sampler "learned").
export function makeNetSearch(net, belief, options = {}) {
  const cfg = { ...DEFAULT_NETSEARCH, ...options };
  if (cfg.sampler === "learned" && !belief) throw Error("The learned sampler needs a hand-guessing model.");
  if (!["learned", "uniform"].includes(cfg.sampler)) throw Error(`Unknown sampler ${cfg.sampler}`);
  const base = makeAgent2(net); // the network alone: rollouts, tribute, return
  const rollout = makeAgent2(net); // its own buffers, used inside rollouts
  const s = new Float32Array(STATE_DIM);
  const stats = {
    decisions: 0,
    searched: 0,
    switched: 0,
    tooLong: 0, // searches stopped by the budget before minWorlds deals
    worlds: 0,
    steps: 0,
    ms: 0,
    maxMs: 0,
  };
  const play = (g, p) => {
    stats.decisions++;
    const options = legalOptions(g, p);
    if (options.length <= 1) return options[0] ?? null;
    if (net.partnerPass && g.trick && g.trick.player % 2 === p % 2) return null;
    if (g.hands[p].length > cfg.maxCards) return base.play(g, p);
    const t0 = performance.now();
    const ranked = netRanking(net, g, p, options, s);
    const list = ranked.slice(0, Math.max(1, cfg.candidates));
    if (cfg.pass && g.trick && !list.includes(null)) list.push(null);
    if (list.length === 1) return list[0];
    stats.searched++;
    const random = seeded(positionSeed(g, p, cfg.seed));
    const cons = constraints(g, p);
    const probs = cfg.sampler === "learned" ? beliefProbs(belief, g, p) : null;
    const team = p % 2,
      before = g.levels.slice();
    const results = list.map(() => []);
    let steps = 0,
      worlds = 0;
    while (worlds < cfg.maxWorlds && steps < cfg.budget) {
      const hands = probs ? sampleLearned(g, p, probs, random, cons) : sampleUniform(g, p, random, cons);
      list.forEach((m, i) => {
        const sim = simulation(g, hands);
        if (m)
          sim.play(
            p,
            m.cards.map((c) => c.id),
            m.key,
          );
        else sim.pass(p);
        let n = 0;
        while (sim.phase === "playing" && n < 3000) {
          const q = sim.turn,
            mv = rollout.play(sim, q);
          if (mv)
            sim.play(
              q,
              mv.cards.map((c) => c.id),
              mv.key,
            );
          else sim.pass(q);
          n++;
        }
        steps += n;
        results[i].push(sim.phase === "playing" ? 0 : handValue(sim.result, before, sim.levels, team));
      });
      worlds++;
      // At the first deal's cost, minWorlds deals would not fit the budget:
      // stop now rather than spend the budget on deals that are not used.
      if (worlds === 1 && steps * cfg.minWorlds > (cfg.gate || cfg.budget)) break;
    }
    // The budget could not fit minWorlds deals (early in a long hand): too
    // few to trust, so the network's pick stands.
    if (worlds < cfg.minWorlds) {
      stats.tooLong++;
      return finish(t0, worlds, steps, list[0]);
    }
    let best = 0,
      bestMean = 0,
      bestSe = 0;
    for (let i = 1; i < list.length; i++) {
      let sum = 0,
        sq = 0;
      for (let w = 0; w < worlds; w++) {
        const d = results[i][w] - results[0][w];
        sum += d;
        sq += d * d;
      }
      const mean = sum / worlds,
        sd = Math.sqrt(Math.max(0, sq - worlds * mean * mean) / Math.max(1, worlds - 1));
      if (mean > bestMean) [best, bestMean, bestSe] = [i, mean, sd / Math.sqrt(worlds)];
    }
    if (best !== 0 && (bestMean <= cfg.margin || bestMean <= cfg.z * bestSe)) best = 0;
    if (best !== 0) stats.switched++;
    return finish(t0, worlds, steps, list[best]);
  };
  const finish = (t0, worlds, steps, move) => {
    stats.worlds += worlds;
    stats.steps += steps;
    const ms = performance.now() - t0;
    stats.ms += ms;
    if (ms > stats.maxMs) stats.maxMs = ms;
    return move;
  };
  play.label = "netsearch";
  play.stats = stats;
  return { play, tributeChoice: base.tributeChoice, returnChoice: base.returnChoice, stats };
}

// "weights=models/match/ppo2.json,belief=models/match/belief.json,budget=200"
export function netSearchFromSpec(spec, readJson) {
  const o = {};
  for (const part of spec.split(",").filter(Boolean)) {
    const [k, v] = part.split("=");
    if (v === undefined) throw Error(`netsearch option without a value: ${part}`);
    o[k] = ["weights", "belief", "sampler"].includes(k) ? v : Number(v);
  }
  const { weights = "models/match/ppo2.json", belief, ...rest } = o;
  for (const k of Object.keys(rest))
    if (!(k in DEFAULT_NETSEARCH)) throw Error(`Unknown netsearch option ${k}`);
  const net = loadNet2(readJson(weights));
  const model = belief ? loadBelief(readJson(belief)) : null;
  return makeNetSearch(net, model, rest);
}
