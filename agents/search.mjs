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
//   4. keeps the candidate with the best average result for its team (levels
//      won minus levels lost). Every candidate sees the same sampled deals, so
//      the comparison is paired and less noisy.
// It switches away from Expert's pick only when another move wins by more than
// a margin, so that sampling noise alone cannot talk it into a worse move.

import { Game, chooseAI, moves } from "../game/dist/engine.js";
import { chooseExpert, unseenCards, _test } from "../game/dist/expert-ai.js";
import { seeded } from "../game/ai/arena.mjs";

const { planScore } = _test;

export const DEFAULT_SEARCH = Object.freeze({
  worlds: 16, // sampled deals per decision
  candidates: 6, // moves examined besides Expert's pick and passing
  rollout: "hard", // AI level that finishes each simulated hand
  margin: 0.15, // levels per hand another move must gain over Expert's pick
});

// A playable copy of the game with the given hands and no logging.
function simulation(g, hands) {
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
function sampleHands(g, p, unseen, random) {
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

function playOut(s, rollout, random) {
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

// The candidate list, Expert's pick first.
export function searchCandidates(g, p, width = DEFAULT_SEARCH.candidates) {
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
  for (const m of [...ranked.slice(0, width), ...(g.trick ? [null] : [])]) {
    if (seen.has(keyOf(m))) continue;
    seen.add(keyOf(m));
    list.push(m);
  }
  return list;
}

// Returns a policy (game, seat) => move | null. `random` drives sampling.
export function makeSearch(options = {}, random = Math.random) {
  const cfg = { ...DEFAULT_SEARCH, ...options };
  const stats = { decisions: 0, searched: 0, switched: 0 };
  const policy = (g, p) => {
    stats.decisions++;
    const list = searchCandidates(g, p, cfg.candidates);
    if (list.length === 1) return list[0];
    stats.searched++;
    const unseen = unseenCards(g, p);
    const team = p % 2;
    const totals = new Array(list.length).fill(0);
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
            ? playOut(s, cfg.rollout, seeded(rolloutSeed))
            : s.result;
        totals[i] += (r.winner === team ? 1 : -1) * r.delta;
      });
    }
    let best = 0;
    for (let i = 1; i < list.length; i++)
      if (totals[i] > totals[best]) best = i;
    if (best !== 0 && (totals[best] - totals[0]) / cfg.worlds <= cfg.margin)
      best = 0;
    if (best !== 0) stats.switched++;
    return list[best];
  };
  policy.label = "search";
  policy.stats = stats;
  return policy;
}
