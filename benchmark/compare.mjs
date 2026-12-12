// Checks that compare OpenGuanDan's recorded behaviour (benchmark/capture.py)
// with our engine and our `openguandan` ruleset. tests/benchmark.test.mjs
// runs them on the recordings in benchmark/fixtures/.

import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { sorted } from "../fast/dist/engine.js";
import {
  CompetitionGame,
  legalPlays,
  returnCandidates,
  tributeCandidates,
} from "../rules/competition.mjs";
import { cardOf, codeOf, handOf, levelOf, moveOf, wireRank, wireType } from "./wire.mjs";

export const readRecording = (path) => JSON.parse(gunzipSync(readFileSync(path)).toString());

const key = (type, rank, codes) => `${type}|${rank}|${[...codes].sort().join(",")}`;
const cardsKey = (codes) => [...codes].sort().join(",");

// OpenGuanDan sends the first lead after a return with the previous hand's
// last play as greaterAction (benchmark/README.md, W2). A lead is a state
// whose action list has no PASS.
export const isLead = (state) => !state.actions.some((a) => a[0] === "PASS");
export const isStale = (state) => isLead(state) && !!state.greater?.[0];

// Legal plays in every recorded play state, both ways. A play only we allow
// is "explained" when OpenGuanDan offers the same cards as another type: a
// straight flush it will not split into a plain straight (RULES.md, D15) or a
// bomb it will not read as a full house (D16).
export function differential(states) {
  const out = {
    plays: 0,
    stale: 0,
    unreadable: 0,
    ogdOnly: [],
    oursOnly: { explained: {}, unexplained: [] },
  };
  for (const s of states) {
    if (s.stage !== "play") continue;
    if (isStale(s)) {
      out.stale++;
      continue;
    }
    out.plays++;
    const level = levelOf(s.level);
    const prev = s.greater?.[0] ? moveOf(s.greater, handOf(s.greater[2]), level) : null;
    if (s.greater?.[0] && !prev) {
      out.unreadable++;
      continue;
    }
    const plays = s.actions.filter((a) => a[0] !== "PASS");
    const ogd = new Set(plays.map((a) => key(a[0], a[1], a[2])));
    const ogdCards = new Map(plays.map((a) => [cardsKey(a[2]), a[0]]));
    const ours = legalPlays(handOf(s.hand), level, prev);
    const ourKeys = new Set(ours.map((m) => key(wireType(m), wireRank(m), m.cards.map(codeOf))));
    for (const k of ogd) if (!ourKeys.has(k)) out.ogdOnly.push({ level: s.level, play: k });
    for (const m of ours) {
      const codes = m.cards.map(codeOf);
      if (ogd.has(key(wireType(m), wireRank(m), codes))) continue;
      const other = ogdCards.get(cardsKey(codes));
      const kind = `${wireType(m)} as ${other}`;
      if (other) out.oursOnly.explained[kind] = (out.oursOnly.explained[kind] ?? 0) + 1;
      else out.oursOnly.unexplained.push({ level: s.level, play: key(wireType(m), wireRank(m), codes) });
    }
  }
  return out;
}

// The cards OpenGuanDan lets a player pay as tribute or return, against our
// candidates under the `openguandan` ruleset.
export function candidateAgreement(states) {
  const out = { tribute: 0, back: 0, disagree: [] };
  const set = (codes) => [...new Set(codes)].sort().join(",");
  for (const s of states) {
    if (s.stage !== "tribute" && s.stage !== "back") continue;
    const level = levelOf(s.level),
      hand = handOf(s.hand);
    const ours =
      s.stage === "tribute"
        ? tributeCandidates(hand, level)
        : returnCandidates(hand, level, null, "openguandan");
    out[s.stage]++;
    const a = set(s.actions.map((x) => x[2][0])),
      b = set(ours.map(codeOf));
    if (a !== b) out.disagree.push({ stage: s.stage, level: s.level, ogd: a, ours: b });
  }
  return out;
}

// Replays one recorded OpenGuanDan match through CompetitionGame: the same
// deals, tributes, returns and plays. Returns a list of every place where our
// game would have done something different (an empty list when it agrees):
// levels, the declarer and level played, Ace failure counts, resisting,
// tribute pairs and cards, returns, the first leader, every turn, every play's
// legality, each finishing order, the end of the match and its winner.
export function replayMatch(match, ruleset = "openguandan") {
  const problems = [];
  const fail = (h, what) => problems.push(`hand ${h}: ${what}`);
  let tributeCards = {};
  const g = new CompetitionGame({
    ruleset,
    manualTribute: true,
    tributeChoice: (game, p, options) =>
      options.find((c) => codeOf(c) === tributeCards[p]) ?? options[0],
  });
  const recorded = (xs) => JSON.stringify(xs.map((x) => JSON.stringify(x)).sort());
  let ended = false;
  match.hands.forEach((hand, h) => {
    if (ended) return fail(h, "hand after the match ended");
    const levels = [levelOf(hand.levels[0]), levelOf(hand.levels[1])];
    if (hand.levels[0] !== hand.levels[2] || hand.levels[1] !== hand.levels[3])
      fail(h, "partners on different levels");
    if (g.levels[0] !== levels[0] || g.levels[1] !== levels[1])
      fail(h, `levels ${g.levels} vs ${levels}`);
    if (h > 0) {
      if (g.levels[g.declarer] !== levelOf(hand.rank))
        fail(h, `level played ${g.levels[g.declarer]} vs ${hand.rank}`);
      if (g.declarer !== hand.belongs % 2) fail(h, `declarer ${g.declarer} vs ${hand.belongs}`);
      if (g.failures[0] !== hand.stuck[0] || g.failures[1] !== hand.stuck[1])
        fail(h, `Ace failures ${g.failures} vs ${hand.stuck}`);
    }
    // Deal OpenGuanDan's cards the way Game.deal starts a hand.
    const copies = {};
    const ids = (codes) => codes.map((c) => cardOf(c, (copies[c] = (copies[c] ?? -1) + 1)));
    tributeCards = {};
    for (const e of hand.events) if (e.e === "tribute") tributeCards[e.seat] = e.action[2][0];
    const firstPlay = hand.events.find((e) => e.e === "play");
    g.round++;
    g.level = g.levels[g.declarer];
    g.hands = hand.deal.map(ids);
    Object.assign(g, {
      order: [],
      trick: null,
      passes: 0,
      lastMoves: ["", "", "", ""],
      lastActualMove: null,
      playedCards: [],
      finishMoves: [null, null, null, null],
      returns: [],
      tributes: [],
      phase: "playing",
    });
    g.turn = g.result ? g.result.order[0] : firstPlay.seat;
    if (g.result) g.tribute();
    const resist = hand.events.find((e) => e.e === "resist");
    const ourResist = g.tributes.filter((t) => t.kind === "resist");
    if (!!resist !== ourResist.length > 0)
      fail(h, `resist ${JSON.stringify(resist)} vs ${ourResist.map((t) => t.from)}`);
    const pays = hand.events.find((e) => e.e === "tribute-result")?.result ?? [];
    const ourPays = g.tributes
      .filter((t) => t.kind === "pay")
      .map((t) => [t.from, t.to, codeOf(t.card)]);
    if (recorded(pays) !== recorded(ourPays))
      fail(h, `tribute ${JSON.stringify(pays)} vs ${JSON.stringify(ourPays)}`);
    for (const e of hand.events.filter((e) => e.e === "back")) {
      const card = g.hands[e.seat].find((c) => codeOf(c) === e.action[2][0]);
      try {
        g.returnTribute(card.id, e.seat);
      } catch (err) {
        fail(h, `return ${e.action[2][0]} by ${e.seat}: ${err.message}`);
      }
    }
    const backs = hand.events.find((e) => e.e === "back-result")?.result ?? [];
    const ourBacks = g.tributes
      .filter((t) => t.kind === "return")
      .map((t) => [t.from, t.to, codeOf(t.card)]);
    if (recorded(backs) !== recorded(ourBacks))
      fail(h, `return ${JSON.stringify(backs)} vs ${JSON.stringify(ourBacks)}`);
    g.phase = "playing";
    g.hands = g.hands.map((x) => sorted(x, g.level));
    if (g.turn !== firstPlay.seat) fail(h, `first lead ${g.turn} vs ${firstPlay.seat}`);
    for (const e of hand.events.filter((e) => e.e === "play")) {
      if (g.phase !== "playing") {
        fail(h, "play after the hand ended");
        break;
      }
      if (g.turn !== e.seat) {
        fail(h, `turn ${g.turn} vs ${e.seat}`);
        g.turn = e.seat;
      }
      try {
        if (e.action[0] === "PASS") g.pass(e.seat);
        else {
          const used = new Set();
          const cards = e.action[2].map((c) => {
            const x = g.hands[e.seat].find((y) => codeOf(y) === c && !used.has(y.id));
            if (!x) throw Error(`no ${c} in hand`);
            used.add(x.id);
            return x;
          });
          const m = moveOf(e.action, cards, g.level);
          if (!m) throw Error("our engine cannot read this play");
          g.play(
            e.seat,
            cards.map((c) => c.id),
            m.key,
          );
        }
      } catch (err) {
        fail(h, `play ${JSON.stringify(e.action)} by ${e.seat}: ${err.message}`);
        break;
      }
    }
    if (!["round-over", "game-over"].includes(g.phase)) fail(h, `phase ${g.phase} at the end`);
    else if (JSON.stringify(g.result.order) !== JSON.stringify(hand.order))
      fail(h, `order ${g.result.order} vs ${hand.order}`);
    if (g.phase === "game-over") ended = true;
  });
  const winner = match.victory[0] > 0 ? 0 : 1;
  if (!ended && match.resets < 50) problems.push("match did not end in our game");
  if (ended && g.result.winner !== winner) problems.push(`winner ${g.result.winner} vs ${winner}`);
  return problems;
}
