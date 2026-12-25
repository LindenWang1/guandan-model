// Search AI: determinized Monte Carlo search ("perfect-information Monte
// Carlo", the method behind strong bridge and Skat programs).
//
// At each real choice it
//   1. lists a few candidate moves: the Expert AI's own pick, the moves that
//      leave the best-planned hand (Expert's plan score), and passing;
//   2. samples possible deals of the unseen cards to the other three seats,
//      matching their public card counts (it never looks at their real cards);
//   3. plays each candidate in every sampled deal and finishes the hand with a
//      fast built-in AI for all four seats (the "rollout");
//   4. compares each candidate with Expert's pick on the same sampled deals
//      (a paired comparison, so the luck of each sampled deal cancels out).
// It leaves Expert's pick only for the candidate with the best average result
// for its team (levels won minus levels lost), and only when that candidate is
// ahead by more than `margin` levels per hand AND by more than `z` standard
// errors of the paired difference. Without that gate the best of several noisy
// estimates beats Expert's pick by chance (the winner's curse), and the agent
// keeps trading Expert's good moves for lucky-looking ones.
// It can also search only late in the hand (`maxCards`), when the rollouts are
// short and the sampled deals are closer to the truth.
// With `keepPartner` it never takes over from a partner who is winning the
// trick, the rule every built-in level follows (PHASE2.md, idea 8).
// Given a learned network (`net`, loaded by agents/neural.mjs), it can also
// add the network's `netCandidates` highest-scoring moves to the candidates,
// or with `netRollout` let the network (always passing to a winning partner)
// finish the simulated hands in all four seats instead (PHASE5.md).
// Each simulated player sees only its own simulated hand, so unlike a true
// perfect-information search no seat plays as if it saw the others' cards.
//
// The defaults are the settings of the frozen results: hidden cards dealt by a
// plain shuffle. `sampler` can deal them better: "facts" keeps to what the
// tribute shows about each hand, and "learned" also draws from the
// hand-guessing model `belief` (agents/belief.mjs).

import { chooseAI, moves, sorted, strength, wild } from "../fast/dist/engine.js";
import { chooseExpert, unseenCards, _test } from "../fast/dist/expert-ai.js";
import { seeded } from "../game/ai/arena.mjs";
import { beliefProbs, constraints, sampleLearned, sampleUniform } from "./belief.mjs";
import { STATE_DIM, encodeAction, encodeState } from "./features.mjs";
import { candidates as netOptions, neuralPolicy, qValues } from "./neural.mjs";
import { gatedBest, keyOf, positionSeed, simulation } from "./simulate.mjs";

export { simulation };

const { planScore } = _test;

export const DEFAULT_SEARCH = Object.freeze({
  worlds: 16, // sampled deals per decision
  candidates: 4, // moves examined besides Expert's pick and passing
  rollout: "expert", // AI level that finishes each simulated hand
  margin: 0.15, // levels per hand another move must gain over Expert's pick
  z: 2, // ...and by this many standard errors of the paired difference
  maxCards: 12, // search only when the searcher holds this many cards or fewer
  keepPartner: 0, // 1: never take over from a partner who is winning the trick
  net: null, // a network from loadNet (agents/neural.mjs), for the next two
  netCandidates: 0, // the network's best moves added to the candidates
  netRollout: 0, // 1: the network, not `rollout`, finishes the simulated hands
  sampler: "shuffle", // how hidden cards are dealt: "shuffle", "facts" or "learned"
  belief: null, // a hand-guessing model from loadBelief, for "learned"
  positional: 0, // 1: seed each decision from the position alone (positionSeed)
  returns: "weakest", // the tribute card handed back: "weakest" or "planned" (plannedReturn)
});

// One possible deal of the unseen cards, consistent with the public counts.
export function sampleHands(g, p, unseen, random) {
  const pool = unseen.slice();
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  let k = 0;
  return g.hands.map((h, q) => {
    if (q === p) return h;
    const part = pool.slice(k, k + h.length);
    k += h.length;
    return part;
  });
}

export function playOut(s, rollout, random) {
  let steps = 0;
  while (s.phase === "playing" && steps++ < 3000) {
    const q = s.turn;
    const m =
      typeof rollout === "function"
        ? rollout(s, q)
        : chooseAI(s, q, rollout, random);
    if (m)
      s.play(
        q,
        m.cards.map((c) => c.id),
        m.key,
      );
    else s.pass(q);
  }
  return s.result;
}

// The card to hand back after receiving tribute that hurts the hand's plan
// least, the rule of the web game's online bots (chooseTributeReturn in
// expert-ai.js), over the cards the rules in force offer. A wild card is never
// handed back while there is another.
export function plannedReturn(g, p, options) {
  let best = null;
  for (const c of options) {
    if (wild(c, g.level) && options.length > 1) continue;
    const rest = g.hands[p].filter((x) => x.id !== c.id);
    const score = planScore(rest, g.level) + strength(c.r, g.level) * 1.5;
    if (!best || score < best.score) best = { c, score };
  }
  return best?.c ?? options[0];
}

// The network's k highest-scoring moves (null is passing), best first.
export function netTop(net, g, p, k) {
  const options = netOptions(g, p);
  if (options.length <= 1 || k <= 0) return options.slice(0, k);
  const s = new Float32Array(STATE_DIM);
  encodeState(g, p, s);
  const q = qValues(
    net,
    s,
    options.map((m) => encodeAction(g, p, m)),
  );
  return options
    .map((m, i) => ({ m, q: q[i] }))
    .sort((a, b) => b.q - a.q)
    .slice(0, k)
    .map((x) => x.m);
}

// The candidate list, Expert's pick first, then any `extra` moves (the
// network's proposals), then the best-planned moves and passing.
export function searchCandidates(
  g,
  p,
  width = DEFAULT_SEARCH.candidates,
  extra = [],
) {
  const hand = g.hands[p],
    options = moves(hand, g.level, g.trick?.move);
  if (!options.length) return [null];
  const finish = options.find((m) => m.cards.length === hand.length);
  if (finish) return [finish];
  const expert = chooseExpert(g, p);
  const used = (m) => new Set(m.cards.map((c) => c.id));
  const ranked = options
    .map((m) => {
      const u = used(m);
      return {
        m,
        s: planScore(
          hand.filter((c) => !u.has(c.id)),
          g.level,
        ),
      };
    })
    .sort((a, b) => a.s - b.s)
    .map((x) => x.m);
  const list = [expert];
  const seen = new Set([keyOf(expert)]);
  for (const m of [
    ...extra,
    ...ranked.slice(0, width),
    ...(g.trick ? [null] : []),
  ]) {
    if (seen.has(keyOf(m))) continue;
    seen.add(keyOf(m));
    list.push(m);
  }
  return list;
}

// Returns a function that deals the hidden cards once, by cfg.sampler.
function dealer(g, p, cfg, random) {
  if (cfg.sampler === "shuffle") {
    const unseen = unseenCards(g, p);
    return () => sampleHands(g, p, unseen, random);
  }
  const cons = constraints(g, p, { tributeTop: true });
  const probs = cfg.sampler === "learned" ? beliefProbs(cfg.belief, g, p) : null;
  const deal = () => (probs ? sampleLearned(g, p, probs, random, cons) : sampleUniform(g, p, random, cons));
  // In hand order, as real hands are held: moves() takes the first card that
  // fits, so the order decides which suits a simulated player spends.
  return () => deal().map((h, q) => (q === p ? h : sorted(h, g.level)));
}

// Returns a policy (game, seat) => move | null. `random` drives sampling.
export function makeSearch(options = {}, random = Math.random) {
  const cfg = { ...DEFAULT_SEARCH, ...options };
  if ((cfg.netCandidates > 0 || cfg.netRollout) && !cfg.net)
    throw Error("netCandidates and netRollout need a network (net)");
  if (!["shuffle", "facts", "learned"].includes(cfg.sampler)) throw Error(`Unknown sampler ${cfg.sampler}`);
  if (cfg.sampler === "learned" && !cfg.belief) throw Error("The learned sampler needs a hand-guessing model (belief)");
  const rollout = cfg.netRollout
    ? neuralPolicy(cfg.net, { takeover: Infinity })
    : cfg.rollout;
  // switchedToNet: switches to a move only the network proposed.
  const stats = { decisions: 0, searched: 0, switched: 0, switchedToNet: 0 };
  const policy = (g, p) => {
    stats.decisions++;
    if (g.hands[p].length > cfg.maxCards) return chooseExpert(g, p);
    const proposals =
      cfg.netCandidates > 0 ? netTop(cfg.net, g, p, cfg.netCandidates) : [];
    let list = searchCandidates(g, p, cfg.candidates, proposals);
    // Expert's pick is first; with a winning partner it is a pass unless a
    // play empties the hand, so keepPartner leaves only that pick.
    if (cfg.keepPartner && g.trick && g.trick.player % 2 === p % 2)
      list = list.slice(0, 1);
    if (list.length === 1) return list[0];
    stats.searched++;
    const draw = cfg.positional ? seeded(positionSeed(g, p)) : random;
    const deal = dealer(g, p, cfg, draw);
    const team = p % 2;
    // results[i][w]: levels for our team when candidate i is played in world w.
    const results = list.map(() => new Float64Array(cfg.worlds));
    for (let w = 0; w < cfg.worlds; w++) {
      const hands = deal();
      const rolloutSeed = Math.floor(draw() * 2 ** 31);
      list.forEach((m, i) => {
        const s = simulation(g, hands);
        if (m)
          s.play(
            p,
            m.cards.map((c) => c.id),
            m.key,
          );
        else s.pass(p);
        const r =
          s.phase === "playing"
            ? playOut(s, rollout, seeded(rolloutSeed))
            : s.result;
        results[i][w] = (r.winner === team ? 1 : -1) * r.delta;
      });
    }
    const best = gatedBest(results, cfg.worlds, cfg);
    if (best !== 0) {
      stats.switched++;
      const k = keyOf(list[best]);
      if (
        proposals.some((m) => keyOf(m) === k) &&
        !searchCandidates(g, p, cfg.candidates).some((m) => keyOf(m) === k)
      )
        stats.switchedToNet++;
    }
    return list[best];
  };
  policy.label = "search";
  if (cfg.returns === "planned") policy.returnChoice = plannedReturn;
  else if (cfg.returns !== "weakest") throw Error(`Unknown returns ${cfg.returns}`);
  policy.stats = stats;
  return policy;
}
