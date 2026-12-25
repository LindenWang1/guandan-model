// What the three searches share: agents/search.mjs (over Expert),
// agents/netsearch.mjs (over our network) and agents/dzsearch.mjs (over
// DanZero's network).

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

// The move and its exact cards as a string; null (a pass) is "pass".
export const keyOf = (m) =>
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

// A random seed made from the position alone, so a search does not depend on
// what was played before it.
export function positionSeed(g, p, seed = 0) {
  const own = g.hands[p].map((c) => c.id).join(",");
  const plays = g.playedCards.length;
  return hash(`${seed}|${g.round}|${g.levels}|${g.declarer}|${p}|${plays}|${g.turn}|${own}`);
}

// The gate every search uses. results[i][w] is candidate i's result in
// sampled deal w, and candidate 0 is the pick of the agent under the search.
// Returns the candidate with the best mean gain over candidate 0, paired deal
// by deal, or 0 unless that gain is more than `margin` and more than `z`
// standard errors: the best of several noisy estimates would otherwise beat
// the agent's own pick by luck (the winner's curse).
// strict: a candidate that differs from candidate 0 in exactly one deal has a
// mean of exactly one standard error, so at z = 1 rounding decides whether it
// passes; strict counts such a tie as not passing.
export function gatedBest(results, worlds, { margin, z, strict = false }) {
  let best = 0,
    bestMean = 0,
    bestSe = 0;
  for (let i = 1; i < results.length; i++) {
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
  if (best !== 0 && (bestMean <= margin || bestMean <= z * bestSe * (strict ? 1 + 1e-9 : 1))) best = 0;
  return best;
}
