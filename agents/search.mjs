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

import { Game, chooseAI, moves } from "../game/dist/engine.js";
import { chooseExpert, unseenCards, _test } from "../game/dist/expert-ai.js";
import { seeded } from "../game/ai/arena.mjs";
import { STATE_DIM, encodeAction, encodeState } from "./features.mjs";
import { candidates as netOptions, neuralPolicy, qValues } from "./neural.mjs";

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
});

// A playable copy of the game with the given hands and no logging.
export function simulation(g, hands) {
  const s = Object.create(Game.prototype);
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

const keyOf = (m) =>
  m
    ? m.key +
      "|" +
      m.cards
        .map((c) => c.id)
        .sort()
        .join()
    : "pass";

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

// Returns a policy (game, seat) => move | null. `random` drives sampling.
export function makeSearch(options = {}, random = Math.random) {
  const cfg = { ...DEFAULT_SEARCH, ...options };
  if ((cfg.netCandidates > 0 || cfg.netRollout) && !cfg.net)
    throw Error("netCandidates and netRollout need a network (net)");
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
    const unseen = unseenCards(g, p);
    const team = p % 2;
    // results[i][w]: levels for our team when candidate i is played in world w.
    const results = list.map(() => new Float64Array(cfg.worlds));
    for (let w = 0; w < cfg.worlds; w++) {
      const hands = sampleHands(g, p, unseen, random);
      const rolloutSeed = Math.floor(random() * 2 ** 31);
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
    const gain = (i) => {
      let sum = 0,
        sq = 0;
      for (let w = 0; w < cfg.worlds; w++) {
        const d = results[i][w] - results[0][w];
        sum += d;
        sq += d * d;
      }
      const mean = sum / cfg.worlds,
        sd = Math.sqrt(
          Math.max(0, sq - cfg.worlds * mean * mean) /
            Math.max(1, cfg.worlds - 1),
        );
      return { mean, se: sd / Math.sqrt(cfg.worlds) };
    };
    let best = 0,
      bestGain = { mean: 0, se: 0 };
    for (let i = 1; i < list.length; i++) {
      const gi = gain(i);
      if (gi.mean > bestGain.mean) [best, bestGain] = [i, gi];
    }
    if (
      best !== 0 &&
      (bestGain.mean <= cfg.margin || bestGain.mean <= cfg.z * bestGain.se)
    )
      best = 0;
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
  policy.stats = stats;
  return policy;
}
