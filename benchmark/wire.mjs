// Conversions between the competition's wire format (used by OpenGuanDan and
// the competition's offline platform) and this repository's engine.
//
// Cards: "S2" is the 2 of spades; suits S H C D are ♠ ♥ ♣ ♦; ranks
// 2-9 T J Q K A; "SB" is the small joker and "HR" the big joker.
// Actions: [type, rank, cards], for example ["Pair", "4", ["H4", "C4"]] or
// ["PASS", "PASS", "PASS"]. Types: Single, Pair, Trips, ThreeWithTwo,
// Straight, ThreePair (our tube), TwoTrips (our plate), StraightFlush,
// Bomb (4 to 10 of a rank), FourKings (the four jokers), PASS, tribute, back.
// The rank of a straight, tube, plate or straight flush is its lowest rank
// ("A" for A-2-3-4-5); of a full house, its triple's rank.

import { moves, sorted, strength } from "../fast/dist/engine.js";

const SUIT = { S: "♠", H: "♥", C: "♣", D: "♦" };
const SUIT_CODE = { "♠": "S", "♥": "H", "♣": "C", "♦": "D" };
const RANK = { T: 10, J: 11, Q: 12, K: 13, A: 14, B: 15, R: 16 };
const RANK_CODE = { 10: "T", 11: "J", 12: "Q", 13: "K", 14: "A", 15: "B", 16: "R" };

export const rankOf = (code) => RANK[code] ?? Number(code);
export const rankCode = (r) => RANK_CODE[r] ?? String(r);

// The two decks' copies of a card share a code; `copy` (0 or 1) tells them
// apart and matches the ids of the engine's deck() ("<copy>-<rank>-<suit>").
export function cardOf(code, copy = 0) {
  const r = rankOf(code[1]);
  if (r >= 15) return { id: `${copy}-${r}`, r, s: "★" };
  return { id: `${copy}-${r}-${SUIT[code[0]]}`, r, s: SUIT[code[0]] };
}

// Cards with distinct ids for a list of codes: the first copy of each code,
// then the second.
export function handOf(codes) {
  const seen = {};
  return codes.map((c) => cardOf(c, (seen[c] = (seen[c] ?? -1) + 1)));
}

export function codeOf(card) {
  if (card.r === 15) return "SB";
  if (card.r === 16) return "HR";
  return SUIT_CODE[card.s] + rankCode(card.r);
}

// Our move types for each wire type.
const TYPE = {
  Single: (t) => t === "Single",
  Pair: (t) => t === "Pair",
  Trips: (t) => t === "Triple",
  ThreeWithTwo: (t) => t === "Full house",
  Straight: (t) => t === "Straight",
  ThreePair: (t) => t === "Tube",
  TwoTrips: (t) => t === "Plate",
  StraightFlush: (t) => t === "Straight flush",
  Bomb: (t) => /^\d+-card bomb$/.test(t),
  FourKings: (t) => t === "Four-joker bomb",
};

export function wireType(m) {
  for (const [wire, test] of Object.entries(TYPE)) if (test(m.type)) return wire;
  throw Error(`No wire type for ${m.type}`);
}

// The wire rank of one of our moves: the first rank of its pattern, which is
// the triple of a full house and the lowest rank of a sequence (our
// templates write A-low sequences with 14 first). Four jokers are "B".
export const wireRank = (m) => rankCode(m.ranks[0]);

const multiset = (codes) => [...codes].sort().join(",");

// One of our moves for a wire action, built from the given cards (which carry
// ids). Returns null if our engine has no move of that type and rank with
// exactly those cards.
export function moveOf(action, cards, level) {
  const [type, rank] = action;
  const test = TYPE[type];
  if (!test) return null;
  return (
    moves(cards, level, null, true).find(
      (m) => test(m.type) && wireRank(m) === rank,
    ) ?? null
  );
}

// The index in actionList of our move m (null for a pass). `how` says which
// rule matched, so callers can count fallbacks:
//   exact       same type, rank and cards;
//   same-cards  the same cards under another reading: OpenGuanDan never lets
//               cards that make a straight flush be played as a plain
//               straight, and reads three level cards and two wild hearts as
//               a bomb, where our engine also allows a straight or a full
//               house (rules/RULES.md, D15 and D16);
//   overlap     same type and rank, the most cards in common;
//   none        nothing playable matches.
export function indexOf(actionList, m) {
  if (!m) {
    const i = actionList.findIndex((a) => a[0] === "PASS");
    return { index: i, how: i >= 0 ? "exact" : "none" };
  }
  const type = wireType(m),
    rank = wireRank(m),
    codes = m.cards.map(codeOf),
    cards = multiset(codes);
  let i = actionList.findIndex(
    (a) => a[0] === type && a[1] === rank && multiset(a[2]) === cards,
  );
  if (i >= 0) return { index: i, how: "exact" };
  i = actionList.findIndex((a) => a[0] !== "PASS" && multiset(a[2]) === cards);
  if (i >= 0) return { index: i, how: "same-cards" };
  let best = -1,
    bestShared = -1;
  actionList.forEach((a, j) => {
    if (a[0] !== type || a[1] !== rank || a[2].length !== codes.length) return;
    const left = [...a[2]];
    let shared = 0;
    for (const c of codes) {
      const k = left.indexOf(c);
      if (k >= 0) {
        shared++;
        left.splice(k, 1);
      }
    }
    if (shared > bestShared) [best, bestShared] = [j, shared];
  });
  if (best >= 0) return { index: best, how: "overlap" };
  return { index: -1, how: "none" };
}

// The level as a number from a wire rank ("2" to "A").
export const levelOf = (code) => rankOf(code);

// Our engine's weakest card, by the order sorted() uses, among the given
// codes: how our agents choose the card to return (the web game's rule).
export function weakest(codes, level) {
  const cards = codes.map((c) => cardOf(c));
  return codeOf(sorted(cards, level)[0]);
}

export { strength };
