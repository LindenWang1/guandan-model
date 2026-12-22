import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { chooseAI, deck } from "../fast/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import {
  Tracker,
  backIndex,
  card2array,
  cardNum,
  codeNum,
  events,
  legalActions,
  platformNums,
  procUniversal,
  recordPlay,
  stateFeatures,
  trackerOf,
  tributeIndex,
} from "../agents/danzero.mjs";
import { CompetitionGame } from "../rules/competition.mjs";
import { codeOf } from "../benchmark/wire.mjs";

// Plays one hand with Expert in all four seats and records, at every turn,
// the game just before the seat acts and the announced actions so far, as
// the platform sends them: one per play and one per pass by a seat still in
// the hand.
function playedHand(seed) {
  const g = new CompetitionGame({ ruleset: "openguandan", random: seeded(seed), manualTribute: false });
  g.deal();
  const announced = [];
  const turns = [];
  const random = seeded(seed + 1);
  let guard = 0;
  while (g.phase === "playing" && guard++ < 2000) {
    const p = g.turn;
    turns.push({ snapshot: { playedCards: g.playedCards.slice(), turn: p }, announced: announced.slice(), finished: g.order.length > 0 });
    const m = chooseAI(g, p, "expert", random);
    if (m) {
      g.play(
        p,
        m.cards.map((c) => c.id),
        m.key,
      );
      announced.push({ pos: p, nums: m.cards.map(cardNum) });
    } else {
      g.pass(p);
      announced.push({ pos: p, nums: [] });
    }
  }
  return { g, turns };
}

test("card numbers follow DanZero's CardToNum for our cards and the platform's codes", () => {
  const seen = new Set();
  for (const c of deck()) {
    const n = cardNum(c);
    assert.equal(codeNum(codeOf(c)), n);
    seen.add(n);
  }
  assert.equal(seen.size, 54);
  assert.equal(codeNum("H2"), 0);
  assert.equal(codeNum("SA"), 25);
  assert.equal(codeNum("SB"), 52);
  assert.equal(codeNum("HR"), 53);
  assert.deepEqual(platformNums(["PASS", "PASS", "PASS"]), []);
  assert.deepEqual(platformNums(["Pair", "3", ["S3", "D3"]]), [14, 40]);
});

test("card2array reads the 4 x 13 matrix rank by rank, and [-1] alone is all -1", () => {
  const a = card2array([0, 13, 13, 51, 52]);
  assert.equal(a[0], 1); // H2: rank 2, suit H
  assert.equal(a[1], 2); // S2 twice: rank 2, suit S
  assert.equal(a[12 * 4 + 3], 1); // DA
  assert.equal(a[52], 1);
  assert.equal(a.reduce((s, x) => s + x, 0), 5);
  assert.ok(card2array([-1]).every((x) => x === -1));
  assert.ok(card2array([]).every((x) => x === 0));
  assert.equal(card2array([5, -1]).reduce((s, x) => s + x, 0), 1);
});

test("without a record, events rebuild the announcements exactly until a player finishes", () => {
  let checked = 0;
  for (let seed = 1; seed <= 40; seed++) {
    const { turns } = playedHand(1000 + seed);
    for (const t of turns) {
      if (t.finished) continue;
      assert.deepEqual(events(t.snapshot), t.announced, `seed ${seed}`);
      checked++;
    }
  }
  assert.ok(checked > 2000);
});

test("recordPlay keeps g.dzEvents equal to the announcements through whole hands", () => {
  for (let seed = 1; seed <= 20; seed++) {
    const g = new CompetitionGame({ ruleset: "openguandan", random: seeded(2000 + seed) });
    g.deal();
    g.dzEvents = [];
    const random = seeded(seed);
    const announced = [];
    while (g.phase === "playing") {
      const p = g.turn;
      assert.deepEqual(events(g), announced);
      const m = chooseAI(g, p, "expert", random);
      recordPlay(g, p, m);
      announced.push({ pos: p, nums: m ? m.cards.map(cardNum) : [] });
    }
  }
});

test("the tracker marks a finished player with [-1] and keeps the counts", () => {
  // Seat 0 goes out with its last card; the next three pass; its partner
  // leads (the client then records [-1] for seat 0 at its turn).
  const t = new Tracker();
  t.remaining = [1, 27, 27, 27];
  t.observe(0, [5]);
  assert.deepEqual(t.over, [0]);
  t.observe(1, []);
  t.observe(2, []);
  t.observe(3, []);
  assert.deepEqual(t.history[0], [[5], [-1]]);
  // Seat 3's pass after seat 1's: the client also records an empty action
  // for seat 1, whose turn the finished seat 0's partner then skips.
  assert.deepEqual(t.history[1], [[], []]);
  assert.deepEqual(t.history[3], [[]]);
  assert.equal(t.seq.at(-1).length, 0);
});

test("state features: our hand, the cards still hidden, the counts and the levels", () => {
  const { turns, g } = playedHand(77);
  const t = turns[Math.floor(turns.length / 2)];
  // Rebuild the game at that turn from the full hand's play record.
  const game = Object.assign(Object.create(Object.getPrototypeOf(g)), g, {
    playedCards: t.snapshot.playedCards,
    turn: t.snapshot.turn,
  });
  const p = t.snapshot.turn;
  const s = stateFeatures(game, p, trackerOf(game));
  assert.equal(s.length, 513);
  const handTotal = s.slice(0, 54).reduce((a, x) => a + x, 0);
  assert.equal(handTotal, game.hands[p].length);
  const playedTotal = t.snapshot.playedCards.reduce((n, x) => n + x.move.cards.length, 0);
  const hidden = s.slice(66, 120).reduce((a, x) => a + x, 0);
  assert.equal(hidden, 108 - handTotal - playedTotal);
  for (const at of [390, 418, 446]) assert.equal(s.slice(at, at + 28).reduce((a, x) => a + x, 0), 1);
  for (const at of [474, 487, 500]) assert.equal(s.slice(at, at + 13).reduce((a, x) => a + x, 0), 1);
  assert.equal(s[500 + game.level - 2], 1);
});

test("the wild-card flags are off without the level's heart", () => {
  const hand = card2array([1, 2, 3]); // H3, H4, H5
  assert.ok(procUniversal(hand, 1).every((x) => x === 0)); // level 2: H2 not held
  const withWild = card2array([0, 1, 2, 3]);
  assert.equal(procUniversal(withWild, 1)[0], 1);
});

test("legal actions include passing when following and every play, going out included", () => {
  const game = new CompetitionGame({ ruleset: "openguandan", random: seeded(9) });
  game.deal();
  const p = game.turn;
  const lead = legalActions(game, p);
  assert.ok(lead.length > 1 && !lead.includes(null));
  const single = lead.find((m) => m.cards.length === 1);
  game.play(p, single.cards.map((c) => c.id), single.key);
  const follow = legalActions(game, game.turn);
  assert.ok(follow.includes(null));
});

test("tribute and return follow DanZero's client on recorded cases", () => {
  // benchmark/fixtures/danzero-back.json: return choices of DanZero's own
  // client (benchmark/dzback_cases.py), with its random draws fixed.
  const cases = JSON.parse(readFileSync("benchmark/fixtures/danzero-back.json", "utf8"));
  assert.ok(cases.length >= 400);
  for (const c of cases) {
    const draw = c.draw === "last" ? (n) => n - 1 : () => 0;
    const ix = backIndex(c.msg, c.mypos, c.tribute_result, draw);
    assert.equal(c.msg.actionList[ix][2][0], c.msg.actionList[c.index][2][0]);
    assert.equal(tributeIndex({ actionList: c.tributeList, curRank: c.msg.curRank }), c.tributeIndex);
  }
});
