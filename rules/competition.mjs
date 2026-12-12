// Competition rules for Guandan, built on the pinned web-game engine.
//
// The pinned engine in game/ is an exact copy of the web game (v3.5.1) and is
// hash-checked, so the results frozen at tag v1.0-df-final stay reproducible.
// This module does not change it. It extends the engine's Game class with a
// choice of three rulesets, each documented rule by rule in rules/RULES.md:
//
//   official     The national rules, 竞技掼蛋竞赛规则（试行） (2022, final
//                interpretation by the 国家体育总局棋牌运动管理中心). Default.
//   openguandan  The OpenGuanDan benchmark simulator (GameAI-NJUPT/OpenGuanDan,
//                snapshot c3e89f9), for matching the benchmark in step 2.
//   webgame      The web game exactly; reproduces the pinned engine move for
//                move (checked in tests/rules.test.mjs).
//
// Card play itself (combinations, wild cards, bombs, beating, leading, going
// out, round end, level-ups) is identical under all three and comes straight
// from the pinned engine. The rulesets differ only in tribute, return tribute
// and the Ace stage.

import {
  Game,
  moves,
  sorted,
  strength,
  wild,
  rankName,
  returnableCards,
} from "../fast/dist/engine.js";
import { recordScore } from "../fast/dist/scorebook.js";

// D-numbers refer to the list of differences in rules/RULES.md.
export const RULESETS = Object.freeze({
  official: Object.freeze({
    name: "official",
    doubleUp: 3, // R-L2
    doubleTribute: "bySize", // D3: bigger card to first place, tie clockwise
    doubleTributeLead: "payerToFirst", // D4
    returnRule: "official", // D5, D6, D7
    aceFailure: "none", // D1: the national rules have no Ace reset
    aceFailLimit: Infinity,
    allAcesDemotion: false, // D2
  }),
  openguandan: Object.freeze({
    name: "openguandan",
    doubleUp: 3,
    doubleTribute: "bySeat", // D3: each loser pays the winner seated before it
    doubleTributeLead: "biggerElseFourth", // D4
    returnRule: "openguandan", // D5, D6, D7
    aceFailure: "partnerLast", // D1: only first place with partner last counts
    aceFailLimit: 4, // D1: reset when the count passes 3 (simulator code)
    allAcesDemotion: false,
  }),
  webgame: Object.freeze({
    name: "webgame",
    doubleUp: null, // the Game's own doubleUp option (3 unless set)
    doubleTribute: "bySize",
    doubleTributeLead: "payerToFirst",
    returnRule: "webgame",
    aceFailure: "any",
    aceFailLimit: 3,
    allAcesDemotion: true,
  }),
});

export const partnerOf = (p) => (p + 2) % 4;
// Seats increase in playing order, so the next player is p + 1. The national
// rules play counterclockwise (Article 8), which makes p - 1, the player who
// plays just before p, the neighbour in the clockwise direction.
export const clockwiseOf = (p) => (p + 3) % 4;

// R-T2: the tribute is the highest card in hand, not counting a wild card
// (the heart of the current level). Several cards can share the highest
// strength (same rank, different suits); the payer chooses among them. They
// are returned in hand order so the default choice matches the web game.
export function tributeCandidates(hand, level) {
  const cards = hand.filter((c) => !wild(c, level));
  if (!cards.length) return [];
  const top = Math.max(...cards.map((c) => strength(c.r, level)));
  return cards.filter((c) => strength(c.r, level) === top);
}

// R-T5: the cards a player may hand back after receiving tribute.
export function returnCandidates(hand, level, receivedId, rule = "official") {
  if (rule === "webgame") return returnableCards(hand, receivedId);
  if (rule === "openguandan") {
    // OpenGuanDan offers every card of face value 10 or lower except a card of
    // the current level (engine/types.py, less_than_ten). It offers nothing
    // when no such card exists, which needs all 27 dealt cards to be above 10
    // or of the level: odds of about 3 in 10^14 (rules/RULES.md, D7). We fall
    // back to the official rule there rather than stall.
    const low = hand.filter((c) => c.r <= 10 && c.r !== level);
    return low.length ? low : smallest(hand, level);
  }
  // Official: "任意一张牌点不超过10的牌…如全手牌均大于10，则还最小的牌".
  // 牌点 is the face value, so a level card of 10 or lower qualifies, and the
  // card just received is not excluded.
  const low = hand.filter((c) => c.r <= 10);
  return low.length ? low : smallest(hand, level);
}

function smallest(hand, level) {
  const min = Math.min(...hand.map((c) => strength(c.r, level)));
  return hand.filter((c) => strength(c.r, level) === min);
}

// The default choices reproduce the web game's own: the first highest card in
// hand order, and the weakest returnable card.
export const defaultTributeChoice = (game, seat, candidates) => candidates[0];
export const defaultReturnChoice = (game, seat, candidates) =>
  sorted(candidates, game.level)[0];

export class CompetitionGame extends Game {
  constructor({
    ruleset = "official",
    tributeChoice = defaultTributeChoice,
    returnChoice = defaultReturnChoice,
    ...options
  } = {}) {
    const rules = typeof ruleset === "string" ? RULESETS[ruleset] : ruleset;
    if (!rules) throw Error(`Unknown ruleset: ${ruleset}`);
    super(rules.doubleUp ? { ...options, doubleUp: rules.doubleUp } : options);
    this.rules = rules;
    this.tributeChoice = tributeChoice;
    this.returnChoice = returnChoice;
  }

  tribute() {
    const R = this.rules,
      order = this.result.order,
      first = order[0],
      double = this.result.partnerPlace === 2,
      losers = double ? order.slice(2) : [order[3]];
    // R-T4: the paying side resists if it holds both Big Jokers between them.
    const bigJokers = losers.reduce(
      (n, p) => n + this.hands[p].filter((c) => c.r === 16).length,
      0,
    );
    if (bigJokers === 2) {
      this.tributes = losers.map((p) => ({ kind: "resist", from: p }));
      this.log("Tribute resisted: losing side holds both Big Jokers.");
      this.turn = first; // R-T6: first place leads
      return;
    }
    const pays = losers.map((p) => {
      const options = tributeCandidates(this.hands[p], this.level);
      const card = this.tributeChoice(this, p, options);
      if (!options.includes(card)) throw Error("Tribute must be a top card.");
      return { p, card };
    });
    let lead;
    if (!double) {
      pays[0].to = first; // R-T1: last place pays first place
      lead = pays[0].p; // R-T6: last place leads
    } else {
      const [a, b] = pays,
        diff = strength(a.card.r, this.level) - strength(b.card.r, this.level);
      if (R.doubleTribute === "bySeat" || diff === 0) {
        for (const t of pays) t.to = clockwiseOf(t.p);
      } else {
        const [big, small] = diff > 0 ? [a, b] : [b, a];
        big.to = first;
        small.to = order[1];
      }
      if (R.doubleTributeLead === "biggerElseFourth")
        lead = diff > 0 ? a.p : diff < 0 ? b.p : order[3];
      else lead = pays.find((t) => t.to === first).p;
    }
    // Record the larger tribute first, as the web game does.
    pays.sort(
      (x, y) =>
        strength(y.card.r, this.level) - strength(x.card.r, this.level) ||
        ((x.p - first + 4) % 4) - ((y.p - first + 4) % 4),
    );
    this.turn = lead;
    for (const t of pays) {
      this.hands[t.p] = this.hands[t.p].filter((c) => c.id !== t.card.id);
      this.hands[t.to].push(t.card);
      this.tributes.push({ kind: "pay", from: t.p, to: t.to, card: t.card });
      this.log(
        `${this.names[t.p]} pays ${rankName(t.card.r)}${t.card.s} to ${this.names[t.to]}.`,
      );
      this.returns.push({ from: t.to, to: t.p, received: t.card.id });
    }
    if (this.manualTribute) {
      this.phase = "tribute";
      return;
    }
    // Returns are made after every tribute is paid (the national rules reveal
    // both returns together), so no return can depend on another.
    for (const item of [...this.returns]) {
      const options = this.returnOptions(item.from);
      this.applyReturn(item.from, this.returnChoice(this, item.from, options));
    }
  }

  returnOptions(p) {
    const item = this.returns.find((x) => x.from === p);
    if (!item) return [];
    return returnCandidates(
      this.hands[p],
      this.level,
      item.received,
      this.rules.returnRule,
    );
  }

  returnTribute(id, p = 0) {
    if (this.phase !== "tribute") throw Error("No tribute to return.");
    const card = this.hands[p].find((c) => c.id === id);
    if (!card) throw Error("Select one card from your hand.");
    this.applyReturn(p, card);
    if (!this.returns.length) this.phase = "playing";
  }

  applyReturn(p, card) {
    const ix = this.returns.findIndex((x) => x.from === p);
    if (ix < 0) throw Error("You have no tribute to return.");
    if (!this.returnOptions(p).some((c) => c.id === card.id))
      throw Error("That card cannot be returned under these rules.");
    const [item] = this.returns.splice(ix, 1);
    this.hands[p] = this.hands[p].filter((c) => c.id !== card.id);
    this.hands[item.to].push(card);
    this.tributes.push({ kind: "return", from: p, to: item.to, card });
    this.log(
      `${this.names[p]} returns ${rankName(card.r)}${card.s} to ${this.names[item.to]}.`,
    );
  }

  endRound() {
    const R = this.rules,
      order = [
        ...this.order,
        ...[0, 1, 2, 3].filter((p) => !this.order.includes(p)),
      ],
      winner = order[0] % 2,
      partnerPlace = order.indexOf(partnerOf(order[0])) + 1,
      // R-L2: 1-2 climbs doubleUp (3), 1-3 climbs 2, 1-4 climbs 1.
      delta = partnerPlace === 2 ? this.doubleUp : partnerPlace === 3 ? 2 : 1;
    const oldLevel = this.level,
      oldDeclarer = this.declarer;
    // R-A1: a team passes A by playing its own A with one player first and
    // the partner not last.
    const gameWon =
      winner === oldDeclarer && oldLevel === 14 && partnerPlace <= 3;
    let demotion = false;
    if (oldLevel === 14 && !gameWon) {
      const failed =
        R.aceFailure === "any" ||
        (R.aceFailure === "partnerLast" && winner === oldDeclarer);
      if (failed) this.failures[oldDeclarer]++;
      const allAces =
        R.allAcesDemotion &&
        winner !== oldDeclarer &&
        this.finishMoves[order[0]]?.as.every((c) => c.r === 14);
      if ((failed && this.failures[oldDeclarer] >= R.aceFailLimit) || allAces) {
        this.levels[oldDeclarer] = 2;
        this.failures[oldDeclarer] = 0;
        demotion = true;
      }
    }
    if (!gameWon) {
      // R-L3: only the winning side climbs, never past A. A demoted Ace team
      // that won the hand stays on 2.
      if (winner !== oldDeclarer || !demotion)
        this.levels[winner] = Math.min(14, this.levels[winner] + delta);
      this.declarer = winner; // R-L4: the winners' level is played next
    }
    this.result = { order, winner, partnerPlace, delta, gameWon, demotion };
    this.scorebook = recordScore(this.scorebook, this.result, this.round);
    this.phase = gameWon ? "game-over" : "round-over";
    this.log(
      `${winner === 0 ? "Team A" : "Team B"} wins 1–${partnerPlace}${gameWon ? " and wins the game!" : `. Now level ${rankName(this.levels[winner])}.`}`,
    );
    if (demotion) this.log("Failed Ace team returns to level 2.");
  }
}

// R-M1/R-M2: the result of a match. A team that passes A wins at once;
// otherwise, when a match stops at its deal or time limit, the higher level
// wins and equal levels are a draw (the national rules then settle knockout
// ties with one extra deal).
export function matchResult(game) {
  if (game.phase === "game-over") return { winner: game.result.winner, by: "A" };
  const [a, b] = game.levels;
  return { winner: a > b ? 0 : b > a ? 1 : null, by: "level" };
}

// Every distinct way to play a combination from a hand. The engine's moves()
// returns one card choice per combination (for example one pair of 7s even
// when the hand could pair 7♠ with 7♦ or with 7♣); a player may play any of
// them, and the choice matters for the cards left behind, such as a straight
// flush. Two cards of the same rank and suit are interchangeable, so plays
// are distinct by rank and suit. Each play is checked by the engine itself.
export function legalPlays(hand, level, previous = null) {
  const byType = new Map(); // "r|s" -> cards of that rank and suit
  for (const c of hand) {
    if (wild(c, level)) continue;
    const k = `${c.r}|${c.s}`;
    if (!byType.has(k)) byType.set(k, []);
    byType.get(k).push(c);
  }
  const wilds = hand.filter((c) => wild(c, level));
  const plays = new Map(); // signature + key -> move
  const checked = new Set();
  for (const template of moves(hand, level, previous)) {
    // Each key the engine can make; enumerate the card choices for it.
    const need = new Map();
    for (const r of template.ranks) need.set(r, (need.get(r) || 0) + 1);
    const ranks = [...need.keys()];
    const perRank = ranks.map((r) => {
      const suits = r >= 15 ? ["★"] : template.suit ? [template.suit] : SUITS4;
      const avail = suits.map((s) => byType.get(`${r}|${s}`)?.length || 0);
      return suitChoices(avail, need.get(r), r >= 15 ? 0 : wilds.length).map(
        (choice) => ({ r, suits, choice }),
      );
    });
    for (const combo of product(perRank)) {
      const used = combo.reduce((n, x) => n + x.choice.wild, 0);
      if (used > wilds.length) continue;
      const cards = [];
      for (const { r, suits, choice } of combo)
        choice.counts.forEach((n, i) => {
          if (n) cards.push(...byType.get(`${r}|${suits[i]}`).slice(0, n));
        });
      cards.push(...wilds.slice(0, used));
      const sig = signature(cards);
      if (checked.has(sig)) continue;
      checked.add(sig);
      for (const m of moves(cards, level, previous, true))
        plays.set(`${sig}#${m.key}`, m);
    }
  }
  return [...plays.values()];
}

const SUITS4 = ["♠", "♥", "♣", "♦"];
export const signature = (cards) =>
  cards
    .map((c) => `${c.r}${c.s}`)
    .sort()
    .join(" ");

// Ways to take k cards of one rank: counts per suit (bounded by what the hand
// holds) plus wild cards for the rest.
function suitChoices(avail, k, maxWild) {
  const out = [];
  const rec = (i, left, counts) => {
    if (i === avail.length) {
      if (left <= maxWild) out.push({ counts: [...counts], wild: left });
      return;
    }
    for (let n = Math.min(avail[i], left); n >= 0; n--) {
      counts.push(n);
      rec(i + 1, left - n, counts);
      counts.pop();
    }
  };
  rec(0, k, []);
  return out;
}

function* product(lists, i = 0, acc = []) {
  if (i === lists.length) {
    yield acc;
    return;
  }
  for (const x of lists[i]) yield* product(lists, i + 1, [...acc, x]);
}
