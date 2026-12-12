// Conformance tests for the competition rules. One test (or more) per rule in
// rules/RULES.md, named by its id: R-* for rules of the specification, D* for
// the differences between rule sources and how each is resolved.

import test from "node:test";
import assert from "node:assert/strict";
import {
  Game,
  beats,
  chooseAI,
  deck,
  moves,
  sorted,
  strength,
  returnableCards,
} from "../game/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import {
  CompetitionGame,
  RULESETS,
  legalPlays,
  matchResult,
  returnCandidates,
  signature,
  tributeCandidates,
} from "../rules/competition.mjs";

// ---------------------------------------------------------------- helpers

const RANKS = { J: 11, Q: 12, K: 13, A: 14, SJ: 15, BJ: 16 };
const copies = new Map();
// c("10♠") or c("BJ"); repeated cards get distinct ids, like the two decks.
function c(text) {
  const joker = text === "SJ" || text === "BJ";
  const r = joker ? RANKS[text] : RANKS[text.slice(0, -1)] || Number(text.slice(0, -1));
  const s = joker ? "★" : text.slice(-1);
  const base = joker ? `${r}` : `${r}-${s}`;
  const n = copies.get(base) || 0;
  copies.set(base, n + 1);
  return { id: `${n % 2}-${base}${n > 1 ? `-${n}` : ""}`, r, s };
}
const hand = (text) => text.trim().split(/\s+/).map(c);
const keysOf = (cards, level, previous = null, exact = true) =>
  moves(cards, level, previous, exact).map((m) => m.key);
// The one move the exact cards make (fails if there is not exactly one key).
function only(text, level) {
  const ms = moves(hand(text), level, null, true);
  assert.equal(ms.length, 1, `${text}: ${ms.map((m) => m.key).join(", ")}`);
  return ms[0];
}
const makes = (text, level, key) =>
  assert.ok(keysOf(hand(text), level).includes(key), `${text} makes ${key}`);
const illegal = (text, level) =>
  assert.deepEqual(keysOf(hand(text), level), [], `${text} is not a play`);
const beatsMove = (a, b, level) =>
  beats(only(a, level), only(b, level));

// A game positioned just after a hand, ready to test tribute.
function afterHand({ ruleset = "official", order, partnerPlace, level = 2, hands, ...opts }) {
  const g = new CompetitionGame({ ruleset, ...opts });
  g.result = { order, partnerPlace };
  g.level = level;
  g.hands = hands.map((h) => (typeof h === "string" ? hand(h) : h));
  g.returns = [];
  g.tributes = [];
  g.tribute();
  return g;
}
const filler = (n, s = "♣") => Array.from({ length: n }, () => `3${s}`).join(" ");
const paid = (g) =>
  g.tributes
    .filter((t) => t.kind === "pay")
    .map((t) => `${t.from}->${t.to}:${t.card.r}${t.card.s}`)
    .sort();

// A game at the end of a hand, for level and Ace tests.
function finish({ ruleset = "official", order, level, declarer, levels, failures = [0, 0], lastMove }) {
  const g = new CompetitionGame({ ruleset });
  g.order = order;
  g.level = level;
  g.declarer = declarer;
  g.levels = levels;
  g.failures = failures;
  g.round = 5;
  if (lastMove) g.finishMoves[order[0]] = lastMove;
  g.endRound();
  return g;
}

function playMatch(g, ai, levelName = "hard", maxHands = 400, onDeal = () => {}) {
  while (g.phase !== "game-over" && g.round < maxHands) {
    g.deal();
    if (g.phase === "tribute")
      for (const item of [...g.returns]) {
        const opts = g.returnOptions(item.from);
        g.returnTribute(sorted(opts, g.level)[0].id, item.from);
      }
    onDeal(g);
    while (g.phase === "playing") {
      const p = g.turn,
        m = chooseAI(g, p, levelName, ai);
      if (m) g.play(p, m.cards.map((x) => x.id), m.key);
      else g.pass(p);
    }
  }
  return g;
}

// --------------------------------------------------------- cards and ranks

test("R-C1 two decks, 108 cards, 27 dealt to each player", () => {
  const d = deck();
  assert.equal(d.length, 108);
  assert.equal(new Set(d.map((x) => x.id)).size, 108);
  for (let r = 2; r <= 14; r++)
    for (const s of ["♠", "♥", "♣", "♦"])
      assert.equal(d.filter((x) => x.r === r && x.s === s).length, 2);
  assert.equal(d.filter((x) => x.r === 15).length, 2);
  assert.equal(d.filter((x) => x.r === 16).length, 2);
  const g = new CompetitionGame({ random: seeded(1) }).deal();
  assert.deepEqual(g.hands.map((h) => h.length), [27, 27, 27, 27]);
});

test("R-C2 order: Big Joker, Small Joker, level card, A, K ... 2", () => {
  const level = 5;
  const order = [16, 15, 5, 14, 13, 12, 11, 10, 9, 8, 7, 6, 4, 3, 2];
  for (let i = 1; i < order.length; i++)
    assert.ok(strength(order[i - 1], level) > strength(order[i], level));
  assert.ok(beatsMove("5♠", "A♠", level));
  assert.ok(beatsMove("SJ", "5♠", level));
  assert.ok(beatsMove("BJ", "SJ", level));
  assert.ok(!beatsMove("A♠", "5♣", level));
});

test("R-C3 the first hand is played at 2, later hands at the winners' level", () => {
  const g = new CompetitionGame({ random: seeded(2) }).deal();
  assert.equal(g.level, 2);
  const h = new CompetitionGame({ random: seeded(2) });
  h.levels = [7, 4];
  h.declarer = 1;
  h.deal();
  assert.equal(h.level, 4);
});

test("R-C4 the hearts of the level are wild for anything but a joker", () => {
  const level = 5;
  makes("7♠ 7♦ 7♣ 5♥", level, "4-card bomb/7/");
  makes("9♠ 10♠ J♠ Q♠ 5♥", level, "Straight flush/13/♠");
  makes("K♠ K♦ K♣ 5♥ 5♥", level, "Full house/13//5");
  illegal("SJ 5♥", level); // no joker pair from a wild
  illegal("SJ SJ BJ 5♥", level); // no four-joker bomb from a wild
  // A heart that is not of the level is an ordinary card.
  illegal("7♠ 6♥", level);
});

test("R-C5 a wild played alone, or two wilds as a pair, are level cards", () => {
  const level = 5;
  assert.deepEqual(keysOf(hand("5♥"), level), ["Single/16/"]);
  assert.deepEqual(keysOf(hand("5♥ 5♥"), level), ["Pair/16/"]);
  // One wild still pairs with any natural card but a joker.
  makes("9♦ 5♥", level, "Pair/9/");
});

// ------------------------------------------------------------ combinations

test("R-K1 single: any one card", () => {
  for (const x of ["2♠", "10♦", "A♣", "SJ", "BJ"])
    assert.equal(only(x, 2).type, "Single");
});

test("R-K2 pair: two cards of one rank, including two Small or two Big Jokers", () => {
  assert.equal(only("8♠ 8♥", 2).type, "Pair");
  assert.equal(only("SJ SJ", 2).type, "Pair");
  assert.equal(only("BJ BJ", 2).type, "Pair");
  illegal("SJ BJ", 2); // a Small and a Big Joker are different ranks
  illegal("8♠ 9♠", 2);
});

test("R-K3 triple: three cards of one rank", () => {
  assert.equal(only("Q♠ Q♥ Q♦", 2).type, "Triple");
  illegal("Q♠ Q♥ K♦", 2);
});

test("R-K4 full house: a triple with a pair, ranked by the triple", () => {
  assert.equal(only("6♠ 6♥ 6♦ 9♣ 9♦", 2).key, "Full house/6//9");
  assert.equal(only("6♠ 6♥ 6♦ BJ BJ", 2).key, "Full house/6//16");
  assert.ok(beatsMove("7♠ 7♥ 7♦ 2♣ 2♦", "6♠ 6♥ 6♦ A♣ A♦", 2));
  illegal("6♠ 6♥ 6♦ 9♣ 10♦", 2); // triple with two singles
  illegal("6♠ 6♥ 6♦ 9♣", 2); // triple with one card
});

test("R-K5 straight: exactly five in sequence, A high or low, no jokers, no wrap", () => {
  assert.equal(only("A♠ 2♥ 3♦ 4♣ 5♠", 3).key, "Straight/5/");
  assert.equal(only("10♠ J♥ Q♦ K♣ A♠", 3).key, "Straight/14/");
  illegal("J♠ Q♥ K♦ A♣ 2♠", 3); // no wrap through A
  illegal("3♠ 4♥ 5♦ 6♣ 7♠ 8♦", 3); // never more than five
  illegal("10♠ J♥ Q♦ K♣ SJ", 3);
  // The level card sits at its own rank inside a run.
  assert.equal(only("5♠ 6♥ 7♦ 8♣ 9♠", 7).key, "Straight/9/");
  illegal("A♠ K♥ Q♦ J♣ 7♠", 7);
});

test("R-K6 tube: exactly three consecutive pairs", () => {
  assert.equal(only("4♠ 4♥ 5♦ 5♣ 6♠ 6♦", 2).key, "Tube/6/");
  assert.equal(only("A♠ A♥ 2♦ 2♣ 3♠ 3♦", 4).key, "Tube/3/");
  assert.equal(only("Q♠ Q♥ K♦ K♣ A♠ A♦", 2).key, "Tube/14/");
  illegal("4♠ 4♥ 5♦ 5♣", 2); // two consecutive pairs are not a play
  illegal("4♠ 4♥ 5♦ 5♣ 6♠ 6♦ 7♠ 7♦", 2);
});

test("R-K7 plate: exactly two consecutive triples", () => {
  assert.equal(only("9♠ 9♥ 9♦ 10♣ 10♠ 10♦", 2).key, "Plate/10/");
  assert.equal(only("A♠ A♥ A♦ 2♣ 2♠ 2♦", 5).key, "Plate/2/");
  assert.equal(only("K♠ K♥ K♦ A♣ A♠ A♦", 5).key, "Plate/14/");
  illegal("8♠ 8♥ 8♦ 9♣ 9♠ 9♦ 10♠ 10♥ 10♦", 2);
});

test("R-K8 bomb: four to ten cards of one rank (eight natural plus two wilds)", () => {
  const level = 5;
  for (let n = 4; n <= 8; n++) {
    const cards = hand(Array.from({ length: n }, (_, i) => `9${"♠♥♣♦"[i % 4]}`).join(" "));
    assert.equal(moves(cards, level, null, true)[0].type, `${n}-card bomb`);
  }
  const ten = hand("9♠ 9♠ 9♥ 9♥ 9♣ 9♣ 9♦ 9♦ 5♥ 5♥");
  assert.ok(keysOf(ten, level).includes("10-card bomb/9/"));
});

test("R-K9 straight flush: five in sequence of one suit, A-2-3-4-5 lowest, 10 to A highest", () => {
  assert.equal(only("A♦ 2♦ 3♦ 4♦ 5♦", 7).key, "Straight flush/5/♦");
  assert.equal(only("10♣ J♣ Q♣ K♣ A♣", 7).key, "Straight flush/14/♣");
  assert.ok(beatsMove("10♣ J♣ Q♣ K♣ A♣", "A♦ 2♦ 3♦ 4♦ 5♦", 7));
});

test("R-K10 four jokers: both Small and both Big Jokers", () => {
  assert.equal(only("SJ SJ BJ BJ", 2).type, "Four-joker bomb");
  illegal("SJ BJ BJ", 2);
});

test("R-K11 nothing else is a play", () => {
  for (const text of [
    "3♠ 3♥ 3♦ 4♣", // triple with a single
    "3♠ 3♥ 4♦ 4♣ 5♠ 5♥ 6♦ 6♣", // four consecutive pairs
    "3♠ 4♥", // two different singles
    "3♠ 3♥ 3♦ 3♣ 4♠ 4♥", // bomb with a pair
  ])
    illegal(text, 2);
});

// --------------------------------------------------------------- beating

test("R-B1 only the same type and number of cards compare; suits never do", () => {
  assert.ok(!beatsMove("9♦", "9♠", 2));
  assert.ok(!beatsMove("9♠ 9♦", "9♥ 9♣", 2));
  assert.ok(!beatsMove("3♠ 4♥ 5♦ 6♣ 7♦", "3♥ 4♦ 5♣ 6♠ 7♠", 2));
  assert.ok(!beatsMove("A♠ A♦", "3♠", 2));
  assert.ok(beatsMove("10♠ 10♦", "9♥ 9♣", 2));
});

test("R-B2 runs compare by their top card, the level card at its own rank", () => {
  assert.ok(beatsMove("Q♠ Q♥ K♦ K♣ A♠ A♦", "J♠ J♥ Q♦ Q♣ K♠ K♦", 2));
  assert.ok(beatsMove("2♠ 2♥ 3♦ 3♣ 4♠ 4♦", "A♠ A♥ 2♦ 2♣ 3♠ 3♦", 9));
  // With 7 as level, 3-4-5-6-7 is still a low straight.
  assert.ok(beatsMove("4♠ 5♥ 6♦ 7♣ 8♠", "3♠ 4♥ 5♦ 6♣ 7♠", 7));
});

test("R-B3 bombs: four jokers, then six or more cards, straight flush, five, four", () => {
  const level = 5;
  const ladder = [
    "A♠ A♥ A♦ A♣", // 4 cards
    "3♠ 3♥ 3♦ 3♣ 3♠", // 5 cards beat any 4
    "A♦ 2♦ 3♦ 4♦ 5♦", // straight flush beats any 5
    "3♠ 3♥ 3♦ 3♣ 3♠ 3♥", // 6 cards beat any straight flush
    "3♠ 3♥ 3♦ 3♣ 3♠ 3♥ 3♦",
    "3♠ 3♥ 3♦ 3♣ 3♠ 3♥ 3♦ 3♣",
    "3♠ 3♥ 3♦ 3♣ 3♠ 3♥ 3♦ 3♣ 5♥",
    "3♠ 3♥ 3♦ 3♣ 3♠ 3♥ 3♦ 3♣ 5♥ 5♥",
    "SJ SJ BJ BJ",
  ];
  const ms = ladder.map((text) => {
    const all = moves(hand(text), level, null, true);
    return all.find((m) => m.bomb && m.cards.length === hand(text).length) || all[0];
  });
  for (let i = 1; i < ms.length; i++) {
    assert.ok(beats(ms[i], ms[i - 1]), `${ladder[i]} beats ${ladder[i - 1]}`);
    assert.ok(!beats(ms[i - 1], ms[i]));
  }
  // Same size: by rank, with the level rank highest.
  assert.ok(beatsMove("5♠ 5♦ 5♣ 5♠", "A♠ A♥ A♦ A♣", level));
  assert.ok(beatsMove("10♠ J♠ Q♠ K♠ A♠", "9♥ 10♥ J♥ Q♥ K♥", level));
  assert.ok(!beatsMove("9♠ 10♠ J♠ Q♠ K♠", "9♥ 10♥ J♥ Q♥ K♥", level));
});

test("R-B4 any bomb beats any other combination", () => {
  const bomb = only("4♠ 4♥ 4♦ 4♣", 2);
  for (const text of ["A♠", "BJ BJ", "10♠ J♥ Q♦ K♣ A♠", "K♠ K♥ K♦ A♣ A♦", "Q♠ Q♥ K♦ K♣ A♠ A♦"])
    assert.ok(beats(bomb, only(text, 2)), text);
});

// ------------------------------------------------------------------ play

function playing(hands, turn = 0, level = 2) {
  const g = new CompetitionGame();
  g.phase = "playing";
  g.level = level;
  g.hands = hands.map(hand);
  g.turn = turn;
  return g;
}
const ids = (g, p, text) =>
  text.split(" ").map((t) => g.hands[p].find((x) => `${x.r}${x.s}` === t.replace(/^J/, "11").replace(/^Q/, "12").replace(/^K/, "13").replace(/^A/, "14")).id);

test("R-P1 the leader may play any combination; the others beat it or pass; no pass on lead", () => {
  const g = playing(["4♠ 9♦", "5♠ 6♦", "7♠ 8♦", "3♣ 3♦"]);
  assert.throws(() => g.pass(0));
  g.play(0, ids(g, 0, "4♠"));
  assert.throws(() => g.play(1, ids(g, 1, "5♠ 6♦")));
  g.pass(1);
  assert.equal(g.turn, 2);
});

test("R-P2 when the other three pass, the last player to play leads again", () => {
  const g = playing(["4♠ 9♦", "5♠ 6♦", "7♠ 8♦", "3♣ 3♦"]);
  g.play(0, ids(g, 0, "9♦"));
  g.pass(1);
  g.pass(2);
  g.pass(3);
  assert.equal(g.turn, 0);
  assert.equal(g.trick, null);
});

test("R-P3 if that player has gone out, the partner leads", () => {
  const g = playing(["9♦", "5♠ 6♦", "7♠ 8♦", "3♣ 3♦"]);
  g.play(0, ids(g, 0, "9♦"));
  g.pass(1);
  g.pass(2);
  g.pass(3);
  assert.equal(g.turn, 2);
});

test("R-P4 a hand ends when both partners are out, or when the third player is out", () => {
  const g = playing(["9♦", "5♠ 6♦", "10♠", "3♣ 3♦"]);
  g.play(0, ids(g, 0, "9♦"));
  g.pass(1);
  g.play(2, ids(g, 2, "10♠"));
  assert.equal(g.phase, "round-over");
  assert.deepEqual(g.result.order.slice(0, 2), [0, 2]);
  assert.equal(g.result.partnerPlace, 2);
  const h = playing(["9♦", "10♠", "4♠ 5♦", "3♣ 3♦"]);
  h.play(0, ids(h, 0, "9♦"));
  h.play(1, ids(h, 1, "10♠"));
  assert.equal(h.phase, "playing");
  h.pass(2);
  h.pass(3);
  assert.equal(h.turn, 3); // seat 1 is out, so its partner leads
  h.play(3, ids(h, 3, "3♣ 3♦"));
  assert.equal(h.phase, "round-over");
  assert.deepEqual(h.result.order, [0, 1, 3, 2]);
  assert.equal(h.result.winner, 0);
  assert.equal(h.result.partnerPlace, 4);
});

test("R-P5 the first leader is drawn at random", () => {
  const seen = new Set();
  for (let s = 1; s <= 64; s++) seen.add(new CompetitionGame({ random: seeded(s) }).deal().turn);
  assert.deepEqual([...seen].sort(), [0, 1, 2, 3]);
});

// ---------------------------------------------------------------- levels

test("R-L1 R-L2 only first place's side climbs: 3 with partner 2nd, 2 with 3rd, 1 with 4th", () => {
  for (const [order, delta] of [
    [[1, 3, 0, 2], 3],
    [[1, 0, 3, 2], 2],
    [[1, 0, 2, 3], 1],
  ]) {
    const g = finish({ order, level: 6, declarer: 0, levels: [6, 4] });
    assert.deepEqual(g.levels, [6, 4 + delta]);
    assert.equal(g.result.delta, delta);
  }
});

test("R-L3 no team climbs past A", () => {
  const g = finish({ order: [1, 3, 0, 2], level: 6, declarer: 0, levels: [6, 12] });
  assert.equal(g.levels[1], 14);
});

test("R-L4 the winners' level is played next", () => {
  const g = finish({ order: [1, 0, 3, 2], level: 6, declarer: 0, levels: [6, 4] });
  assert.equal(g.declarer, 1);
  g.random = seeded(9);
  g.deal();
  assert.equal(g.level, 6);
});

// ------------------------------------------------------------------- Ace

test("R-A1 a team passes A playing its own A, one player first and the partner not last", () => {
  for (const ruleset of Object.keys(RULESETS))
    for (const order of [[0, 2, 1, 3], [0, 1, 2, 3]]) {
      const g = finish({ ruleset, order, level: 14, declarer: 0, levels: [14, 9] });
      assert.equal(g.phase, "game-over", `${ruleset} ${order}`);
      assert.equal(matchResult(g).winner, 0);
    }
});

test("R-A2 first place at A with the partner last, or on the other side's level, does not pass A", () => {
  for (const ruleset of Object.keys(RULESETS)) {
    const g = finish({ ruleset, order: [0, 1, 3, 2], level: 14, declarer: 0, levels: [14, 9] });
    assert.equal(g.phase, "round-over");
    const h = finish({ ruleset, order: [0, 2, 1, 3], level: 9, declarer: 1, levels: [14, 9] });
    assert.equal(h.phase, "round-over");
    assert.equal(h.declarer, 0); // A is played next
  }
});

test("D1 Ace failures: none officially; partner last only, reset on the 4th, in OpenGuanDan; any, reset on the 3rd, in the web game", () => {
  // Official: no count, no reset, however often the Ace team fails.
  let g = finish({ order: [0, 1, 3, 2], level: 14, declarer: 0, levels: [14, 9], failures: [9, 0] });
  assert.deepEqual([g.levels, g.result.demotion], [[14, 9], false]);
  g = finish({ order: [1, 3, 0, 2], level: 14, declarer: 0, levels: [14, 9], failures: [9, 0] });
  assert.deepEqual(g.levels, [14, 12]);
  // OpenGuanDan: losing the Ace hand does not count; first with partner last does.
  g = finish({ ruleset: "openguandan", order: [1, 0, 3, 2], level: 14, declarer: 0, levels: [14, 9], failures: [2, 0] });
  assert.equal(g.failures[0], 2);
  g = finish({ ruleset: "openguandan", order: [0, 1, 3, 2], level: 14, declarer: 0, levels: [14, 9], failures: [2, 0] });
  assert.deepEqual([g.failures[0], g.levels[0], g.result.demotion], [3, 14, false]);
  g = finish({ ruleset: "openguandan", order: [0, 1, 3, 2], level: 14, declarer: 0, levels: [14, 9], failures: [3, 0] });
  assert.deepEqual([g.failures[0], g.levels[0], g.result.demotion, g.declarer], [0, 2, true, 0]);
  // Web game: any hand at A that does not pass counts; the third resets.
  g = finish({ ruleset: "webgame", order: [1, 0, 3, 2], level: 14, declarer: 0, levels: [14, 9], failures: [1, 0] });
  assert.deepEqual([g.failures[0], g.levels[0]], [2, 14]);
  g = finish({ ruleset: "webgame", order: [1, 0, 3, 2], level: 14, declarer: 0, levels: [14, 9], failures: [2, 0] });
  assert.deepEqual([g.failures[0], g.levels[0], g.result.demotion], [0, 2, true]);
});

test("D2 only the web game sends the Ace team to 2 when an opponent goes out first on Aces", () => {
  const aces = only("A♠ A♥ A♦", 14);
  for (const [ruleset, demoted] of [["official", false], ["openguandan", false], ["webgame", true]]) {
    const g = finish({ ruleset, order: [1, 0, 3, 2], level: 14, declarer: 0, levels: [14, 9], lastMove: aces });
    assert.equal(g.result.demotion, demoted, ruleset);
    assert.equal(g.levels[0], demoted ? 2 : 14);
  }
});

// --------------------------------------------------------------- tribute

const mixed = (top) => `${top} ${filler(26)}`;

test("R-T1 from the second hand, last place pays first place; after 1-2 both losers pay", () => {
  const first = new CompetitionGame({ random: seeded(4) }).deal();
  assert.deepEqual(first.tributes, []);
  let g = afterHand({ order: [0, 1, 2, 3], partnerPlace: 4, hands: [filler(27), filler(27), filler(27), mixed("A♠")] });
  assert.deepEqual(paid(g), ["3->0:14♠"]);
  g = afterHand({ order: [0, 2, 1, 3], partnerPlace: 2, hands: [filler(27), mixed("K♠"), filler(27), mixed("A♠")] });
  assert.equal(paid(g).length, 2);
});

test("R-T2 the tribute is the highest card except a wild; a non-wild level card counts as high", () => {
  assert.deepEqual(tributeCandidates(hand("5♥ 5♥ A♠ K♦ 3♣"), 5).map((x) => x.r), [14]);
  assert.deepEqual(tributeCandidates(hand("5♥ 5♠ A♠"), 5).map((x) => `${x.r}${x.s}`), ["5♠"]);
  assert.deepEqual(tributeCandidates(hand("5♥ SJ BJ A♠"), 5).map((x) => x.r), [16]);
});

test("R-T3 after 1-2 the bigger tribute goes to first place, the smaller to the partner", () => {
  const g = afterHand({ order: [0, 2, 1, 3], partnerPlace: 2, hands: [filler(27), mixed("K♠"), filler(27), mixed("A♠")] });
  assert.deepEqual(paid(g), ["1->2:13♠", "3->0:14♠"]);
  const h = afterHand({ order: [0, 2, 1, 3], partnerPlace: 2, hands: [filler(27), mixed("A♠"), filler(27), mixed("K♠")] });
  assert.deepEqual(paid(h), ["1->0:14♠", "3->2:13♠"]);
});

test("R-T3 equal tributes go clockwise: each loser pays the winner who plays just before it", () => {
  const g = afterHand({ order: [0, 2, 3, 1], partnerPlace: 2, hands: [filler(27), mixed("A♠"), filler(27), mixed("A♦")] });
  assert.deepEqual(paid(g), ["1->0:14♠", "3->2:14♦"]);
  const h = afterHand({ order: [2, 0, 3, 1], partnerPlace: 2, hands: [filler(27), mixed("A♠"), filler(27), mixed("A♦")] });
  assert.deepEqual(paid(h), ["1->0:14♠", "3->2:14♦"]);
});

test("R-T4 the paying side resists with both Big Jokers, held by one player or one each", () => {
  for (const hands of [
    [filler(27), mixed("A♠"), filler(27), `BJ BJ ${filler(25)}`],
    [filler(27), `BJ ${filler(26)}`, filler(27), `BJ ${filler(26)}`],
  ]) {
    const g = afterHand({ order: [0, 2, 1, 3], partnerPlace: 2, hands });
    assert.deepEqual(g.tributes.map((t) => t.kind), ["resist", "resist"]);
    assert.equal(g.turn, 0); // R-T6: first place leads
  }
  const single = afterHand({ order: [0, 1, 2, 3], partnerPlace: 4, hands: [filler(27), `BJ ${filler(26)}`, filler(27), `BJ ${filler(26)}`] });
  assert.deepEqual(paid(single), ["3->0:16★"]); // one Big Joker alone must be paid
});

test("R-T5 the receiver hands back a card of 10 or lower, or the smallest card if it has none", () => {
  assert.deepEqual(returnCandidates(hand("A♠ 10♦ 9♣ J♠"), 2, null).map((x) => x.r).sort(), [10, 9].sort());
  assert.deepEqual(returnCandidates(hand("A♠ K♦ J♣ J♠ BJ"), 2, null).map((x) => x.r), [11, 11]);
  const g = afterHand({ order: [0, 1, 2, 3], partnerPlace: 4, hands: [`7♦ ${filler(26)}`, filler(27), filler(27), mixed("A♠")] });
  const back = g.tributes.find((t) => t.kind === "return");
  assert.equal(back.from, 0);
  assert.equal(back.to, 3);
  assert.ok(back.card.r <= 10);
  assert.deepEqual(g.hands.map((h) => h.length), [27, 27, 27, 27]);
});

test("R-T6 last place leads after a single tribute; the player who paid first place after a double", () => {
  let g = afterHand({ order: [0, 1, 2, 3], partnerPlace: 4, hands: [filler(27), filler(27), filler(27), mixed("A♠")] });
  assert.equal(g.turn, 3);
  g = afterHand({ order: [0, 2, 1, 3], partnerPlace: 2, hands: [filler(27), mixed("A♠"), filler(27), mixed("K♠")] });
  assert.equal(g.turn, 1);
  g = afterHand({ order: [0, 2, 1, 3], partnerPlace: 2, hands: [filler(27), mixed("K♠"), filler(27), mixed("A♠")] });
  assert.equal(g.turn, 3);
});

test("R-T7 tribute and return cards are public", () => {
  const g = afterHand({ order: [0, 1, 2, 3], partnerPlace: 4, hands: [`7♦ ${filler(26)}`, filler(27), filler(27), mixed("A♠")] });
  assert.deepEqual(g.tributes.map((t) => t.kind), ["pay", "return"]);
  assert.ok(g.history.some((line) => line.includes("pays A♠")));
  const back = g.tributes.find((t) => t.kind === "return").card;
  assert.ok(g.history.some((line) => line.includes(`returns ${back.r}${back.s}`)));
});

test("D3 OpenGuanDan assigns double tribute by seat, not by size", () => {
  const hands = [filler(27), mixed("K♠"), filler(27), mixed("A♠")];
  assert.deepEqual(paid(afterHand({ order: [0, 2, 1, 3], partnerPlace: 2, hands })), ["1->2:13♠", "3->0:14♠"]);
  const hands2 = [filler(27), mixed("A♠"), filler(27), mixed("K♠")];
  assert.deepEqual(paid(afterHand({ ruleset: "openguandan", order: [0, 2, 1, 3], partnerPlace: 2, hands: hands2 })), ["1->0:14♠", "3->2:13♠"]);
  // Here size and seat disagree: seat 1 pays seat 0 whatever the cards.
  assert.deepEqual(paid(afterHand({ ruleset: "openguandan", order: [0, 2, 1, 3], partnerPlace: 2, hands })), ["1->0:13♠", "3->2:14♠"]);
  assert.deepEqual(paid(afterHand({ hands, order: [0, 2, 1, 3], partnerPlace: 2 })), ["1->2:13♠", "3->0:14♠"]);
});

test("D4 after equal double tributes: officially the player who paid first place leads; in OpenGuanDan fourth place", () => {
  const hands = [filler(27), mixed("A♠"), filler(27), mixed("A♦")];
  // Seat 1 pays seat 0 (first place) in both; fourth place is seat 3.
  assert.equal(afterHand({ order: [0, 2, 3, 1], partnerPlace: 2, hands }).turn, 1);
  assert.equal(afterHand({ ruleset: "webgame", order: [0, 2, 3, 1], partnerPlace: 2, hands }).turn, 1);
  assert.equal(afterHand({ ruleset: "openguandan", order: [0, 2, 3, 1], partnerPlace: 2, hands }).turn, 1);
  assert.equal(afterHand({ ruleset: "openguandan", order: [0, 2, 1, 3], partnerPlace: 2, hands }).turn, 3);
  assert.equal(afterHand({ order: [0, 2, 1, 3], partnerPlace: 2, hands }).turn, 1);
});

test("D5 level cards of 10 or lower: returnable officially and in the web game, never in OpenGuanDan", () => {
  const h = hand("5♠ 5♥ 9♦ A♠");
  const show = (cs) => cs.map((x) => `${x.r}${x.s}`).sort();
  assert.deepEqual(show(returnCandidates(h, 5, null, "official")), ["5♠", "5♥", "9♦"]);
  assert.deepEqual(show(returnCandidates(h, 5, null, "webgame")), ["5♠", "5♥", "9♦"]);
  assert.deepEqual(show(returnCandidates(h, 5, null, "openguandan")), ["9♦"]);
});

test("D6 the card just received: returnable officially and in OpenGuanDan, not in the web game", () => {
  const h = hand("5♠ 9♦ A♠");
  const got = h[0].id; // a non-wild level 5 paid as tribute at level 5
  assert.ok(returnCandidates(h, 5, got, "official").some((x) => x.id === got));
  assert.ok(!returnCandidates(h, 5, got, "webgame").some((x) => x.id === got));
  // OpenGuanDan excludes it only because it is a level card (D5).
  const h2 = hand("8♠ 9♦ A♠");
  assert.ok(returnCandidates(h2, 5, h2[0].id, "openguandan").some((x) => x.id === h2[0].id));
});

test("D7 with no card of 10 or lower: the smallest officially and in OpenGuanDan here, any card in the web game", () => {
  const h = hand("A♠ K♦ J♣ BJ");
  assert.deepEqual(returnCandidates(h, 2, null, "official").map((x) => x.r), [11]);
  assert.deepEqual(returnCandidates(h, 2, null, "openguandan").map((x) => x.r), [11]);
  assert.equal(returnCandidates(h, 2, null, "webgame").length, 4);
  assert.deepEqual(returnableCards(h, null), returnCandidates(h, 2, null, "webgame"));
});

test("D8 the payer chooses among equal top cards; any other choice is refused", () => {
  const hands = [filler(27), filler(27), filler(27), `A♠ A♦ ${filler(25)}`];
  const g = afterHand({
    order: [0, 1, 2, 3],
    partnerPlace: 4,
    hands,
    tributeChoice: (game, seat, options) => {
      assert.deepEqual(options.map((x) => x.s), ["♠", "♦"]);
      return options[1];
    },
  });
  assert.deepEqual(paid(g), ["3->0:14♦"]);
  assert.throws(() =>
    afterHand({ order: [0, 1, 2, 3], partnerPlace: 4, hands, tributeChoice: (game, seat) => game.hands[seat].at(-1) }),
  );
  // Returns are a choice too, checked against the ruleset.
  const m = afterHand({ order: [0, 1, 2, 3], partnerPlace: 4, manualTribute: true, hands: [`7♦ 9♠ ${filler(25)}`, filler(27), filler(27), mixed("A♠")] });
  assert.equal(m.phase, "tribute");
  const ace = m.hands[0].find((x) => x.r === 14);
  assert.throws(() => m.returnTribute(ace.id, 0));
  m.returnTribute(m.hands[0].find((x) => x.r === 9).id, 0);
  assert.equal(m.phase, "playing");
});

// ------------------------------------------------------------ move choice

// Every distinct sub-hand, checked by the engine's exact validator.
function bruteForce(cards, level, previous = null) {
  const types = new Map();
  for (const x of cards) {
    const k = `${x.r}|${x.s}`;
    if (!types.has(k)) types.set(k, []);
    types.get(k).push(x);
  }
  const groups = [...types.values()];
  const found = new Set();
  const rec = (i, chosen) => {
    if (chosen.length > 10) return;
    if (i === groups.length) {
      if (!chosen.length) return;
      const sig = signature(chosen);
      for (const m of moves(chosen, level, previous, true)) found.add(`${sig}#${m.key}`);
      return;
    }
    for (let n = 0; n <= groups[i].length; n++) rec(i + 1, [...chosen, ...groups[i].slice(0, n)]);
  };
  rec(0, []);
  return found;
}

test("D9 legalPlays lists every legal card choice, exactly (brute force on 300 hands)", () => {
  const random = seeded(77);
  const pool = deck().filter((x) => x.r <= 7 || x.r >= 15); // dense: more combinations
  for (let n = 0; n < 300; n++) {
    const level = 2 + Math.floor(random() * 6);
    const cards = [];
    const left = [...pool];
    const size = 9 + Math.floor(random() * 4);
    while (cards.length < size) cards.push(left.splice(Math.floor(random() * left.length), 1)[0]);
    let previous = null;
    if (n % 3 === 1) previous = moves(cards, level)[Math.floor(random() * 5)] || null;
    const expected = bruteForce(cards, level, previous);
    const got = new Set(legalPlays(cards, level, previous).map((m) => `${signature(m.cards)}#${m.key}`));
    assert.deepEqual([...got].sort(), [...expected].sort(), `hand ${n}`);
    // The engine's own list has one card choice for every combination there is.
    const keys = new Set([...expected].map((x) => x.split("#")[1]));
    assert.deepEqual(new Set(moves(cards, level, previous).map((m) => m.key)), keys, `keys ${n}`);
  }
});

test("D9 every play from legalPlays is accepted by Game.play", () => {
  const g = new CompetitionGame({ random: seeded(5) }).deal();
  const plays = legalPlays(g.hands[g.turn], g.level);
  assert.ok(plays.length > moves(g.hands[g.turn], g.level).length);
  for (const m of plays.slice(0, 200)) {
    const t = new CompetitionGame({ random: seeded(5) }).deal();
    t.play(t.turn, m.cards.map((x) => x.id), m.key);
  }
});

test("D10 five cards of one suit in sequence are a straight flush, never a plain straight", () => {
  assert.deepEqual(keysOf(hand("3♠ 4♠ 5♠ 6♠ 7♠"), 9), ["Straight flush/7/♠"]);
  // With a wild (here as 2 or 7) the same cards can be either.
  assert.deepEqual(
    keysOf(hand("3♠ 4♠ 5♠ 6♠ 9♥"), 9).sort(),
    ["Straight flush/6/♠", "Straight flush/7/♠", "Straight/6/", "Straight/7/"].sort(),
  );
});

test("D11 card counts follow from public play, so always showing them hides nothing", () => {
  // After tribute every player again holds 27 (R-T5), and every play is
  // public, so each count is 27 minus the cards that player has played.
  for (let seed = 7; seed <= 9; seed++) {
    const g = new CompetitionGame({ random: seeded(seed) });
    playMatch(g, seeded(seed + 1), "hard", 4, (game) => {
      assert.deepEqual(game.hands.map((h) => h.length), [27, 27, 27, 27]);
    });
    const counts = [27, 27, 27, 27];
    for (const { player, move } of g.playedCards) counts[player] -= move.cards.length;
    const left = g.hands.map((h) => h.length);
    assert.deepEqual(counts, left);
  }
});

// ----------------------------------------------------------------- match

test("R-M1 R-M2 passing A wins the match at once; at a deal limit the higher level wins", () => {
  const g = new CompetitionGame();
  g.levels = [9, 6];
  assert.deepEqual(matchResult(g), { winner: 0, by: "level" });
  g.levels = [6, 6];
  assert.equal(matchResult(g).winner, null);
  const h = finish({ order: [1, 3, 0, 2], level: 14, declarer: 1, levels: [9, 14] });
  assert.deepEqual(matchResult(h), { winner: 1, by: "A" });
});

// ------------------------------------------------- whole-match checks

test("the webgame ruleset reproduces the pinned engine move for move (100 hard and 5 expert matches)", () => {
  for (let s = 1; s <= 105; s++) {
    const level = s > 100 ? "expert" : "hard";
    const a = new Game({ random: seeded(s), manualTribute: true });
    const b = new CompetitionGame({ ruleset: "webgame", random: seeded(s), manualTribute: true });
    const aiA = seeded(s ^ 99),
      aiB = seeded(s ^ 99);
    while (a.phase !== "game-over" && a.round < (level === "expert" ? 12 : 400)) {
      a.deal();
      b.deal();
      for (const g of [a, b])
        while (g.phase === "tribute") {
          const item = g.returns[0];
          const opts = returnableCards(g.hands[item.from], item.received);
          g.returnTribute(sorted(opts, g.level)[0].id, item.from);
        }
      assert.deepEqual(b.hands, a.hands, `seed ${s} hand ${a.round}`);
      assert.deepEqual([b.turn, b.level, b.tributes], [a.turn, a.level, a.tributes]);
      while (a.phase === "playing") {
        const p = a.turn,
          m = chooseAI(a, p, level, aiA),
          n = chooseAI(b, b.turn, level, aiB);
        assert.equal(n?.key, m?.key);
        if (m) {
          a.play(p, m.cards.map((x) => x.id), m.key);
          b.play(p, n.cards.map((x) => x.id), n.key);
        } else {
          a.pass(p);
          b.pass(p);
        }
      }
      assert.deepEqual(
        [b.result, b.levels, b.failures, b.declarer, b.phase],
        [a.result, a.levels, a.failures, a.declarer, a.phase],
      );
    }
  }
});

test("whole matches keep every card and finish under each ruleset (60 matches each)", () => {
  const stats = {};
  for (const ruleset of Object.keys(RULESETS)) {
    const s = (stats[ruleset] = { games: 0, hands: 0, doubles: 0, resists: 0, demotions: 0 });
    for (let seed = 1; seed <= 60; seed++) {
      const g = new CompetitionGame({ ruleset, random: seeded(seed) });
      playMatch(g, seeded(seed * 31), "hard", 400, (game) => {
        const all = game.hands.flat();
        assert.equal(all.length, 108);
        assert.equal(new Set(all.map((x) => x.id)).size, 108);
        assert.deepEqual(game.hands.map((h) => h.length), [27, 27, 27, 27]);
        assert.ok(game.levels.every((l) => l >= 2 && l <= 14));
        assert.equal(game.level, game.levels[game.declarer]);
        s.hands++;
        s.doubles += game.tributes.filter((t) => t.kind === "pay").length === 2;
        s.resists += game.tributes.some((t) => t.kind === "resist");
        s.demotions += !!game.result?.demotion;
      });
      assert.equal(g.phase, "game-over", `${ruleset} seed ${seed}`);
      s.games++;
    }
    assert.ok(s.doubles > 0 && s.resists > 0, ruleset);
  }
  assert.equal(stats.official.demotions, 0);
});
