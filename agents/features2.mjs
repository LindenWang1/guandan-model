// Feature encoding, version 2, for agents trained on whole matches.
//
// Version 1 (features.mjs) describes one hand: own cards, unseen cards, what
// each seat has played, card counts, the level and the trick on the table. A
// player in a whole match also knows
//
//   - the match: both teams' levels, which team's level is being played,
//     failed attempts at the Ace, and how the last hand ended;
//   - the tribute: which cards changed hands before play began, and so which
//     cards another seat is known to hold until it plays them;
//   - who has already finished, and in which place;
//   - the order of play: the last plays, most recent first.
//
// The state is the version 1 state followed by those four parts. The action
// is the version 1 action followed by two flags, so that the same network can
// also choose the card to hand back after receiving tribute (a "return") and,
// when several cards tie for highest, which one to pay as tribute.
//
// As in version 1, every number is in [0, 1] and only what the acting player
// knows is used: other seats' hands are read only for their size, and a card
// is "known" in another hand only if this player saw it change hands.

import { STATE_DIM as STATE1_DIM, ACTION_DIM as ACTION1_DIM, TYPES, typeIndex, encodeState, encodeAction } from "./features.mjs";
import { moves, wild } from "../fast/dist/engine.js";

export const HISTORY = 12; // plays remembered, most recent first
const CARD16 = 16; // ranks 2..A out of 8, two jokers out of 2, wilds out of 2
const SHAPE = TYPES.length + 3;
const PLAY_DIM = 4 + SHAPE + CARD16; // relative seat, shape, cards

export const MATCH_DIM =
  13 + // our level, 2..A
  13 + // their level
  1 + // this hand is played at our level
  2 + // failed Ace attempts, ours and theirs, out of 3
  1 + // hands played so far, out of 50
  3 + // last hand: none, we won, they won
  3; // last hand's margin: 1, 2 or 3 levels
export const TRIBUTE_DIM =
  4 + // this hand began with: no tribute, resisted, single, double
  2 + // we paid, we received
  3 * CARD16; // cards known to be in partner's, next and previous hands
export const FINISH_DIM = 4 * 4; // place (1st..4th) of self, partner, next, previous
export const HISTORY_DIM = HISTORY * PLAY_DIM;

export const STATE_DIM = STATE1_DIM + MATCH_DIM + TRIBUTE_DIM + FINISH_DIM + HISTORY_DIM;
export const ACTION_DIM = ACTION1_DIM + 2; // + "this is a return", "this is a tribute"

const relative = (p) => [(p + 2) % 4, (p + 1) % 4, (p + 3) % 4]; // partner, next, previous

function cards16(cards, level, out, o) {
  const n = new Array(17).fill(0);
  let wilds = 0;
  for (const c of cards) {
    if (wild(c, level)) wilds++;
    else n[c.r]++;
  }
  for (let r = 2; r <= 14; r++) out[o++] = n[r] / 8;
  out[o++] = n[15] / 2;
  out[o++] = n[16] / 2;
  out[o++] = wilds / 2;
  return o;
}

function shape(m, out, o) {
  const t = typeIndex(m.type);
  if (t >= 0) out[o + t] = 1;
  o += TYPES.length;
  out[o++] = Math.min(m.value ?? 0, 20) / 20;
  out[o++] = (m.bomb ?? 0) / 12;
  out[o++] = Math.min(m.cards.length, 10) / 10;
  return o;
}

// Cards this player saw go into another seat's hand during the tribute and
// that the seat has not played since. The player sees a tribute card paid to
// anyone (tribute is shown), and a returned card only if it gave or got it.
// Cards are matched by rank and suit, not by id: an observer cannot tell two
// copies of a card apart, so when the seat plays a card like the one it got,
// the one it got counts as played.
export function knownHoldings(g, p) {
  const held = [[], [], [], []];
  for (const t of g.tributes ?? []) {
    if (t.kind !== "pay" && t.kind !== "return") continue;
    if (t.kind === "return" && t.from !== p && t.to !== p) continue;
    if (t.to === p) continue;
    held[t.to].push(t.card);
  }
  for (const e of g.playedCards ?? [])
    for (const c of e.move.cards) {
      const list = held[e.player],
        i = list.findIndex((x) => x.r === c.r && x.s === c.s);
      if (i >= 0) list.splice(i, 1);
    }
  return held;
}

function tributeKind(g) {
  const t = g.tributes ?? [];
  if (!t.length) return 0;
  if (t.some((x) => x.kind === "resist")) return 1;
  return t.filter((x) => x.kind === "pay").length === 1 ? 2 : 3;
}

export function encodeState2(g, p, out = new Float32Array(STATE_DIM)) {
  out.fill(0);
  const base = out.subarray(0, STATE1_DIM);
  encodeState(g, p, base);
  // During the tribute a hand can hold 28 cards, which version 1 (made for
  // play, at most 27) would scale past 1. Such counts are capped at 1.
  for (let i = 0; i < STATE1_DIM; i++) if (base[i] > 1) base[i] = 1;
  let o = STATE1_DIM;
  const us = p % 2,
    them = 1 - us,
    level = g.level;

  // The match.
  const levels = g.levels ?? [level, level];
  out[o + levels[us] - 2] = 1;
  o += 13;
  out[o + levels[them] - 2] = 1;
  o += 13;
  out[o++] = (g.declarer ?? us) === us ? 1 : 0;
  const failures = g.failures ?? [0, 0];
  out[o++] = Math.min(failures[us], 3) / 3;
  out[o++] = Math.min(failures[them], 3) / 3;
  out[o++] = Math.min(Math.max((g.round ?? 1) - 1, 0), 50) / 50;
  // During a hand, g.result still holds how the previous hand ended.
  const last = g.round > 1 ? g.result ?? null : null;
  if (!last) out[o] = 1;
  else out[o + (last.winner === us ? 1 : 2)] = 1;
  o += 3;
  if (last) out[o + Math.min(Math.max(last.delta, 1), 3) - 1] = 1;
  o += 3;

  // The tribute.
  out[o + tributeKind(g)] = 1;
  o += 4;
  const t = g.tributes ?? [];
  out[o++] = t.some((x) => x.kind === "pay" && x.from === p) ? 1 : 0;
  out[o++] = t.some((x) => x.kind === "pay" && x.to === p) ? 1 : 0;
  const held = knownHoldings(g, p);
  for (const q of relative(p)) o = cards16(held[q], level, out, o);

  // Finishing places.
  const order = g.order ?? [];
  for (const q of [p, ...relative(p)]) {
    const place = order.indexOf(q);
    if (place >= 0) out[o + place] = 1;
    o += 4;
  }

  // The last plays, most recent first.
  const plays = g.playedCards ?? [];
  for (let k = 0; k < HISTORY; k++) {
    const e = plays[plays.length - 1 - k];
    if (!e) {
      o += PLAY_DIM;
      continue;
    }
    const seat = e.player === p ? 0 : 1 + relative(p).indexOf(e.player);
    out[o + seat] = 1;
    o += 4;
    o = shape(e.move, out, o);
    o = cards16(e.move.cards, level, out, o);
  }
  if (o !== STATE_DIM) throw Error(`state encoding size ${o}`);
  return out;
}

// A play (or a pass, m = null).
export function encodeAction2(g, p, m, out = new Float32Array(ACTION_DIM)) {
  out.fill(0);
  encodeAction(g, p, m, out.subarray(0, ACTION1_DIM));
  return out;
}

function capped(out) {
  for (let i = 0; i < out.length; i++) if (out[i] > 1) out[i] = 1;
  return out;
}

// Handing one card over before play: kind "return" or "tribute". It is
// described as the engine describes that card played alone (its rank at this
// level, the card used) followed by the hand that would be left.
export function encodeCardChoice(g, p, card, kind, out = new Float32Array(ACTION_DIM)) {
  const single = moves([card], g.level).find((m) => m.type === "Single");
  if (!single) throw Error(`No single for card ${card.id}`);
  out.fill(0);
  capped(encodeAction(g, p, single, out.subarray(0, ACTION1_DIM)));
  out[ACTION1_DIM + (kind === "return" ? 0 : 1)] = 1;
  return out;
}
