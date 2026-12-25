// Guessing the hidden hands (step 5).
//
// A player sees its own hand and every card played, so it knows which cards
// are still hidden and how many each other seat holds, but not who holds
// which. Search (agents/netsearch.mjs) needs possible deals of those hidden
// cards. This module
//
//   - describes what a player knows for a hand-guessing model (beliefState):
//     its own hand, the hidden cards, the level, and for each other seat the
//     cards it holds, has played and is known to hold from the tribute, its
//     finishing place, whether it resisted the tribute, and what it passed on;
//   - states the answer the model learns (beliefLabels): for each of the 54
//     card kinds (rank and suit, plus the two jokers) with hidden copies, how
//     its one or two hidden copies are split among the other three seats;
//   - runs a trained model (loadBelief, beliefProbs) and samples deals from
//     it (sampleLearned), or samples deals uniformly (sampleUniform).
//
// Both samplers keep these facts: each seat's card count, the cards it is
// known to hold from the tribute, and, when the tribute was resisted, that the
// resisting side holds both Big Jokers. With tributeTop (constraints) they
// also keep to a payer having given its highest card. They never read another
// seat's real hand except for its size.
//
// Tribute and return cards are shown to all under the official rules (R-T7
// in rules/RULES.md), so every seat knows them here. (The network's features,
// agents/features2.mjs, count a return as seen only by the two seats
// involved; they are left as trained.)
//
// Seats are described relative to the player: partner, next, previous.

import { SUITS, strength } from "../fast/dist/engine.js";
import { unseenCards } from "../fast/dist/expert-ai.js";
import { TYPES, typeIndex } from "./features.mjs";

export const KINDS = 54;
export const OUTCOMES = 6; // splits of two copies: aa bb cc ab ac bc
// For one hidden copy the split is just its holder: outcomes 0, 1, 2.
export const PAIRS = [
  [0, 0],
  [1, 1],
  [2, 2],
  [0, 1],
  [0, 2],
  [1, 2],
];
export const relative = (p) => [(p + 2) % 4, (p + 1) % 4, (p + 3) % 4];
export const kindOf = (c) => (c.r <= 14 ? (c.r - 2) * 4 + SUITS.indexOf(c.s) : 52 + c.r - 15);
const BIG_JOKER = 53;

const PASS_DIM = 2 * TYPES.length + 1;
const SEAT_DIM = KINDS + KINDS + 1 + 4 + 1 + PASS_DIM; // played, known, cards, place, resisted, passes
export const BELIEF_DIM = KINDS + KINDS + 13 + 3 * SEAT_DIM;

// Who passed on what, rebuilt from the plays in order (passes are not
// recorded). Between two consecutive plays, every seat still holding cards
// that came between them in turn order passed on the first. Returns, for
// each pass, { seat, holder, move }: the seat that passed, the seat winning
// the trick and its move.
export function passEvents(g) {
  const plays = g.playedCards ?? [],
    out = [];
  const lastPlay = [-1, -1, -1, -1];
  plays.forEach((e, i) => (lastPlay[e.player] = i));
  const order = g.order ?? [];
  // A seat in the finishing order went out on its last play.
  const outAfter = (s, i) => order.includes(s) && lastPlay[s] <= i;
  const passesUntil = (i, stop) => {
    const a = plays[i].player;
    for (let k = 1; k <= 3; k++) {
      const s = (a + k) % 4;
      if (s === stop) return;
      if (!outAfter(s, i)) out.push({ seat: s, holder: a, move: plays[i].move });
    }
  };
  for (let i = 0; i + 1 < plays.length; i++) {
    const a = plays[i].player,
      b = plays[i + 1].player;
    if (b === a) passesUntil(i, -1);
    // When a seat plays its last cards and its partner plays next, the plays
    // alone cannot tell whether the partner played over the finishing move
    // or everyone passed and the partner led. Players nearly always let a
    // partner's trick stand (the network's rule, and every built-in level's),
    // so this counts it as everyone passing.
    else if (outAfter(a, i) && b === (a + 2) % 4) passesUntil(i, -1);
    else passesUntil(i, b);
  }
  if (plays.length && g.phase === "playing") {
    const i = plays.length - 1;
    if (g.trick) passesUntil(i, g.turn);
    else passesUntil(i, -1);
  }
  return out;
}

// Cards each seat is known to hold from this hand's tribute and returns, by
// kind: what it received and has not handed on or played. Played cards are
// matched by kind, as an observer cannot tell two copies apart.
export function tributeHoldings(g) {
  const held = [0, 1, 2, 3].map(() => new Array(KINDS).fill(0));
  for (const t of g.tributes ?? []) {
    if (t.kind !== "pay" && t.kind !== "return") continue;
    const k = kindOf(t.card);
    if (held[t.from][k] > 0) held[t.from][k]--;
    held[t.to][k]++;
  }
  for (const e of g.playedCards ?? [])
    for (const c of e.move.cards) {
      const k = kindOf(c);
      if (held[e.player][k] > 0) held[e.player][k]--;
    }
  return held;
}

// Seats whose side resisted the tribute (and so held both Big Jokers).
export function resisters(g) {
  return (g.tributes ?? []).filter((t) => t.kind === "resist").map((t) => t.from);
}

export function beliefState(g, p, out = new Float32Array(BELIEF_DIM)) {
  out.fill(0);
  let o = 0;
  for (const c of g.hands[p]) out[o + kindOf(c)] += 0.5;
  o += KINDS;
  for (const c of unseenCards(g, p)) out[o + kindOf(c)] += 0.5;
  o += KINDS;
  out[o + g.level - 2] = 1;
  o += 13;
  const held = tributeHoldings(g),
    played = [[], [], [], []],
    resisted = resisters(g),
    order = g.order ?? [];
  for (const e of g.playedCards ?? []) played[e.player].push(...e.move.cards);
  const passes = passEvents(g);
  for (const q of relative(p)) {
    for (const c of played[q]) out[o + kindOf(c)] += 0.5;
    o += KINDS;
    for (let k = 0; k < KINDS; k++) out[o + k] = Math.min(held[q][k], 2) / 2;
    o += KINDS;
    out[o++] = g.hands[q].length / 27;
    const place = order.indexOf(q);
    if (place >= 0) out[o + place] = 1;
    o += 4;
    out[o++] = resisted.includes(q) ? 1 : 0;
    // Passing while an opponent wins the trick: per trick type, the lowest
    // value passed on (as 1 - value / 20, 0 for none) and how often (/ 5).
    let partnerPasses = 0;
    for (const e of passes) {
      if (e.seat !== q) continue;
      if (e.holder % 2 === q % 2) {
        partnerPasses++;
        continue;
      }
      const t = typeIndex(e.move.type);
      if (t < 0) continue;
      const v = 1 - Math.min(e.move.value ?? 0, 20) / 20;
      const at = o + 2 * t;
      if (v > out[at]) out[at] = v;
      out[at + 1] = Math.min(out[at + 1] + 0.2, 1);
    }
    o += 2 * TYPES.length;
    out[o++] = Math.min(partnerPasses, 5) / 5;
  }
  if (o !== BELIEF_DIM) throw Error(`belief encoding size ${o}`);
  return out;
}

// The answer: for each kind, the index of its hidden copies' split among the
// relative seats (see PAIRS), or 255 when it has no hidden copy. Training
// data only: this reads the other seats' real hands.
export function beliefLabels(g, p, out = new Uint8Array(KINDS)) {
  const holders = Array.from({ length: KINDS }, () => []);
  relative(p).forEach((q, i) => {
    for (const c of g.hands[q]) holders[kindOf(c)].push(i);
  });
  for (let k = 0; k < KINDS; k++) out[k] = splitIndex(holders[k]);
  return out;
}

export function splitIndex(h) {
  if (h.length === 0) return 255;
  if (h.length === 1) return h[0];
  const [a, b] = h[0] <= h[1] ? h : [h[1], h[0]];
  return PAIRS.findIndex(([x, y]) => x === a && y === b);
}

// A trained model (ml/train_belief.py): JSON { belief: 1, dim, layers:
// [{ in, out, w, b }] }, w row-major (out x in) as base64 float32 like the
// networks of ml/dmc2.py, ReLU between layers, KINDS * OUTCOMES outputs.
export function loadBelief(json) {
  if (json.belief !== 1 || json.dim !== BELIEF_DIM) throw Error("Not a hand-guessing model of this version.");
  const floats = (b64) => {
    const bytes = Buffer.from(b64, "base64");
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4).slice();
  };
  const layers = json.layers.map((L) => ({ in: L.in, out: L.out, w: floats(L.w), b: floats(L.b) }));
  if (layers[0].in !== BELIEF_DIM || layers.at(-1).out !== KINDS * OUTCOMES) throw Error("Wrong layer sizes.");
  const width = Math.max(BELIEF_DIM, ...layers.map((L) => L.out));
  return { meta: json.meta ?? {}, layers, x: new Float32Array(width), y: new Float32Array(width), s: new Float32Array(BELIEF_DIM) };
}

// Inputs are rounded as the training data stores them (agents/beliefgen.mjs),
// so the model sees exactly what it was trained on.
export const SCALE = 254;

export function beliefLogits(model, state) {
  let x = model.x,
    y = model.y;
  for (let i = 0; i < state.length; i++) x[i] = Math.round(state[i] * SCALE) / SCALE;
  let n = state.length;
  model.layers.forEach((L, k) => {
    const last = k === model.layers.length - 1;
    for (let j = 0; j < L.out; j++) {
      let sum = L.b[j];
      const row = j * L.in;
      for (let i = 0; i < n; i++) sum += L.w[row + i] * x[i];
      y[j] = last || sum > 0 ? sum : 0;
    }
    [x, y] = [y, x];
    n = L.out;
  });
  return x.slice(0, KINDS * OUTCOMES);
}

// probs[k][outcome] for the player's view of g (0 where not possible).
export function beliefProbs(model, g, p) {
  const s = beliefState(g, p, model.s),
    z = beliefLogits(model, s),
    probs = [];
  for (let k = 0; k < KINDS; k++) {
    const u = Math.round(s[KINDS + k] * 2),
      n = u === 2 ? 6 : u === 1 ? 3 : 0,
      row = new Float64Array(OUTCOMES);
    if (n) {
      let top = -Infinity,
        sum = 0;
      for (let j = 0; j < n; j++) top = Math.max(top, z[k * OUTCOMES + j]);
      for (let j = 0; j < n; j++) sum += row[j] = Math.exp(z[k * OUTCOMES + j] - top);
      for (let j = 0; j < n; j++) row[j] /= sum;
    }
    probs.push(row);
  }
  return probs;
}

// What the player knows for certain: hidden cards by kind, each other seat's
// room (cards held), and per kind the copies some seat must hold (tribute)
// and the seats a copy may go to (Big Jokers after a resisted tribute).
// tributeTop adds one more fact: a tribute is the payer's highest card that is
// not wild (rules/RULES.md, R-T2), and everyone sees it. So the payer holds no
// higher card but wild ones and any it was handed back (those are `forced`),
// and no Big Joker, since a side with both would have resisted. Without it a
// quarter to a half of the sampled deals after a tribute break that rule. It
// is off by default so that the results recorded without it replay.
export function constraints(g, p, { tributeTop = false } = {}) {
  const rel = relative(p),
    byKind = Array.from({ length: KINDS }, () => []);
  for (const c of unseenCards(g, p)) byKind[kindOf(c)].push(c);
  const room = rel.map((q) => g.hands[q].length);
  const held = tributeHoldings(g);
  // Never more forced copies than hidden ones (a safeguard; the bookkeeping
  // above keeps them equal or fewer).
  const forced = Array.from({ length: KINDS }, (_, k) => {
    const f = rel.map((q) => held[q][k]);
    let extra = f[0] + f[1] + f[2] - byKind[k].length;
    for (let i = 2; extra > 0 && i >= 0; i--) {
      const cut = Math.min(f[i], extra);
      f[i] -= cut;
      extra -= cut;
    }
    return f;
  });
  const allowed = Array.from({ length: KINDS }, () => [true, true, true]);
  const res = resisters(g);
  if (res.length) allowed[BIG_JOKER] = rel.map((q) => res.includes(q));
  for (const t of tributeTop ? (g.tributes ?? []) : []) {
    const i = t.kind === "pay" ? rel.indexOf(t.from) : -1;
    if (i < 0) continue;
    const top = strength(t.card.r, g.level);
    for (let k = 0; k < KINDS; k++) {
      const r = k < 52 ? 2 + (k >> 2) : k - 37, // 15 and 16 are the jokers
        isWild = k < 52 && r === g.level && SUITS[k % 4] === "♥";
      if (!isWild && (strength(r, g.level) > top || k === BIG_JOKER)) allowed[k][i] = false;
    }
  }
  return { rel, byKind, room, forced, allowed };
}

// Assigns kind k's hidden copies to relative seats by `split` (an array of
// relative seat indices, one per copy) and returns the cards per seat.
function place(byKind, k, split, hands) {
  split.forEach((i, j) => hands[i].push(byKind[k][j]));
}

const counts = (split) => split.reduce((c, i) => (c[i]++, c), [0, 0, 0]);
const splitOf = (u, j) => (u === 1 ? [j] : PAIRS[j]);

// The splits of kind k still possible: they hold the forced copies, use only
// allowed seats and fit the room left.
function possible(k, u, cons, room) {
  const out = [];
  for (let j = 0; j < (u === 2 ? 6 : 3); j++) {
    const split = splitOf(u, j),
      c = counts(split);
    if (c.some((n, i) => n > cons.forced[k][i] && !cons.allowed[k][i])) continue;
    if (c.some((n, i) => n < cons.forced[k][i])) continue;
    if (c.some((n, i) => n - cons.forced[k][i] > room[i])) continue;
    out.push(j);
  }
  return out;
}

// Kinds with the fewest allowed seats first. The restrictions are nested (each
// payer is barred from every card above its tribute, so one payer's barred
// cards include the other's), and in this order a kind always finds room. Kinds
// with the same number keep their order.
const byAllowed = (cons, kinds) => {
  const n = (k) => cons.allowed[k].filter(Boolean).length;
  return kinds.sort((a, b) => n(a) - n(b));
};

// Room left after the forced copies are set aside.
function freeRoom(cons) {
  const room = cons.room.slice();
  for (let k = 0; k < KINDS; k++) for (let i = 0; i < 3; i++) room[i] -= cons.forced[k][i];
  return room;
}

// Assembles full hands (with the player's own) from per-relative-seat lists.
function assemble(g, p, cons, rel3) {
  const hands = g.hands.map((h) => h);
  cons.rel.forEach((q, i) => (hands[q] = rel3[i]));
  hands[p] = g.hands[p];
  return hands;
}

function shuffle(a, random) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// A deal drawn uniformly from all deals that keep to `cons`. Restricted copies
// (Big Jokers after a resisted tribute, and with tributeTop the cards a payer
// cannot hold) are placed first, each to an allowed seat with chance proportional to its room left,
// which is how a uniformly random deal places them; the rest are shuffled
// into the room left.
export function sampleUniform(g, p, random, cons = constraints(g, p)) {
  const room = freeRoom(cons),
    rel3 = [[], [], []],
    rest = [];
  for (const k of byAllowed(cons, [...Array(KINDS).keys()])) {
    const cards = cons.byKind[k].slice(),
      forced = cons.forced[k];
    for (let i = 0; i < 3; i++) for (let n = 0; n < forced[i]; n++) rel3[i].push(cards.pop());
    if (cons.allowed[k].every(Boolean)) rest.push(...cards);
    else
      for (const c of cards) {
        const w = room.map((r, i) => (cons.allowed[k][i] ? r : 0)),
          total = w.reduce((x, y) => x + y, 0);
        if (total <= 0) throw Error("No room for a restricted card.");
        let u = random() * total,
          i = 0;
        while (i < 2 && u >= w[i]) u -= w[i++];
        rel3[i].push(c);
        room[i]--;
      }
  }
  shuffle(rest, random);
  let at = 0;
  for (let i = 0; i < 3; i++) {
    rel3[i].push(...rest.slice(at, at + room[i]));
    at += room[i];
  }
  if (at !== rest.length) throw Error("Hidden cards and room do not match.");
  return assemble(g, p, cons, rel3);
}

// A deal drawn from the model's guess. Restricted kinds (Big Jokers after a
// resisted tribute) come first, then the rest in a random order; each split
// is drawn in proportion to the model's probability among the splits still
// possible (forced copies held, allowed seats, room left). Room is counted
// without the forced copies, which are reserved from the start, so the room
// left always equals the hidden copies left and a possible split always
// exists. If the possible splits all had probability 0 (softmax never gives
// 0, but kept safe), one is drawn uniformly.
export function sampleLearned(g, p, probs, random, cons = constraints(g, p)) {
  const room = freeRoom(cons),
    rel3 = [[], [], []],
    first = [],
    kinds = [];
  for (let k = 0; k < KINDS; k++)
    if (cons.byKind[k].length) (cons.allowed[k].every(Boolean) ? kinds : first).push(k);
  shuffle(kinds, random);
  for (const k of [...byAllowed(cons, first), ...kinds]) {
    const u = cons.byKind[k].length,
      ok = possible(k, u, cons, room);
    if (!ok.length) throw Error(`No possible split for kind ${k}.`);
    const w = ok.map((j) => probs[k][j]),
      total = w.reduce((x, y) => x + y, 0);
    let pick = ok[ok.length - 1];
    if (total > 0) {
      let r = random() * total;
      for (let n = 0; n < ok.length; n++) {
        if (r < w[n]) {
          pick = ok[n];
          break;
        }
        r -= w[n];
      }
    } else pick = ok[Math.floor(random() * ok.length)];
    const split = splitOf(u, pick),
      c = counts(split);
    place(cons.byKind, k, split, rel3);
    for (let i = 0; i < 3; i++) room[i] -= c[i] - cons.forced[k][i];
  }
  return assemble(g, p, cons, rel3);
}
