// One of our agents as a seat of the benchmark (see benchmark/driver.py).
//
//   node benchmark/seat.mjs --agent <spec> --seed <n>
//
// <spec> is any agent agents/tournament.mjs accepts (hard, expert,
// search[:...], deep[:...], neural-pass:<weights.json>, ...). A relative
// weights path is read from the repository root, wherever the seat is started.
// The seat reads the competition's JSON messages from standard input, one per
// line, and answers each with one line: {"actIndex": i} for an "act" message,
// {} otherwise.
//
// The agent sees only what a player at the table sees. Before each decision
// the seat rebuilds a game in our engine from the messages so far: its own
// hand (from the act message), every card played this hand, who has
// finished, the trick to beat, the levels, and how many cards each player
// holds. The other three hands are filled with a random deal of the unseen
// cards with the right counts, so an agent that read them would learn
// nothing. The chosen move is matched to OpenGuanDan's action list by type,
// rank and cards (benchmark/wire.mjs, indexOf).
//
// Tribute and return are not choices the hand-level agents were built for:
// for them the seat pays the first top card in hand order and returns its
// weakest card, the web game's own rules (rules/competition.mjs,
// defaultTributeChoice and defaultReturnChoice). Those that plan their return
// (deep, expert-planned, and search with returns=planned) hand back the card
// whose loss leaves the best plan (agents/search.mjs, plannedReturn). deep
// also gets the table as netsearch does below, since it values a hand by what
// its result does to the match. A whole-match agent,
// neural2:<weights.json> (agents/neural2.mjs), makes both choices itself and
// also sees the match: the levels, the last hand's result, the tribute and
// the Ace attempts that failed, as the seat has followed them in the
// messages. A returned card is shown to it only if it gave or got the card,
// as in training (agents/features2.mjs).
//
// netsearch:<options> (agents/netsearch.mjs, step 5) is the same network
// with search on top. It makes the tribute and return choices with the
// network, as above. For its plays the seat rebuilds the table as a
// CompetitionGame under OpenGuanDan's rules (rules/competition.mjs), so a hand
// that ends inside a simulated play-out moves the levels as OpenGuanDan
// would. Search never looks at the randomly filled hands: it deals its own
// guesses from what the seat has seen (agents/belief.mjs). Its statistics
// (searched choices, time per choice) are added to SEATSTATS as "search".
//
// danzero-port (agents/danzero.mjs) is DanZero's published network played
// from our engine's state: its plays are the network's values over
// OpenGuanDan's own action list, and its tribute and return follow DanZero's
// client's fixed rules on the messages, so it plays as bot:danzero does
// (benchmark/dzparity.mjs checks the state, the values and the choices on
// traces of bot:danzero), apart from the return cards that DanZero's client
// draws at random, which here follow the same rule with other random draws.
// dzsearch:<options> (agents/dzsearch.mjs) is that network with search on
// top; it pays and returns tribute as danzero-port does. Its statistics are added to SEATSTATS as "search".
//
// On exit the seat writes one line to standard error, "SEATSTATS <json>",
// counting its decisions and how each move was matched.

import { parseArgs } from "node:util";
import { createInterface } from "node:readline";
import { fileURLToPath, pathToFileURL } from "node:url";
import { existsSync, readFileSync } from "node:fs";
import { Game, chooseAI, deck, sorted } from "../fast/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { makeAgent } from "../agents/tournament.mjs";
import { loadNet2, makeAgent2 } from "../agents/neural2.mjs";
import { netSearchFromSpec } from "../agents/netsearch.mjs";
import {
  backIndex,
  card2array,
  dzValues,
  loadDanZero,
  platformNums,
  stateFeatures,
  tributeIndex,
} from "../agents/danzero.mjs";
import { dzSearchFromSpec } from "../agents/dzsearch.mjs";
import {
  CompetitionGame,
  defaultReturnChoice,
  defaultTributeChoice,
  tributeCandidates,
} from "../rules/competition.mjs";
import { cardOf, codeOf, handOf, indexOf, levelOf, moveOf } from "./wire.mjs";

const isPass = (a) => !a || !a[0] || a[0] === "PASS";

export class SeatState {
  constructor() {
    this.myPos = null;
    this.lastWinner = null;
    this.lastResult = null; // { winner, partnerPlace, delta } of the last hand
    this.round = 0;
    this.failures = [0, 0]; // failed Ace attempts per team (OpenGuanDan's rule)
    this.handLevel = null;
    this.handDeclarer = null;
    this.newHand();
  }

  newHand() {
    this.plays = []; // {player, action} for every play (not pass) this hand
    this.counts = [27, 27, 27, 27];
    this.order = [];
    this.tributes = []; // as in the engine: { kind, from, to, card }
  }

  // Updates the state from a message. Returns nothing.
  observe(msg) {
    if (msg.type === "notify" && msg.stage === "beginning") {
      this.myPos = msg.myPos;
      this.newHand();
      this.round++;
      const levels = this.levels(msg);
      // A team that has left A starts its count of failed attempts again.
      for (const t of [0, 1]) if (levels[t] !== 14) this.failures[t] = 0;
      this.handLevel = levelOf(msg.curRank);
      this.handDeclarer = this.declarerOf(levels, this.handLevel);
    } else if (msg.type === "notify" && msg.stage === "tribute") {
      for (const [from, to, code] of msg.result)
        this.tributes.push({ kind: "pay", from, to, card: cardOf(code) });
    } else if (msg.type === "notify" && msg.stage === "anti-tribute") {
      for (const from of msg.antiPos) this.tributes.push({ kind: "resist", from });
    } else if (msg.type === "notify" && msg.stage === "back") {
      for (const [from, to, code] of msg.result)
        this.tributes.push({ kind: "return", from, to, card: cardOf(code) });
    } else if (msg.type === "notify" && msg.stage === "play") {
      if (!isPass(msg.curAction)) {
        const p = msg.curPos;
        this.plays.push({ player: p, action: msg.curAction });
        this.counts[p] -= msg.curAction[2].length;
        if (this.counts[p] === 0) this.order.push(p);
      }
    } else if (msg.type === "notify" && msg.stage === "episodeOver") {
      const order = msg.order,
        winner = order[0] % 2,
        partnerPlace = order.indexOf((order[0] + 2) % 4) + 1;
      this.lastWinner = winner;
      this.lastResult = { winner, partnerPlace, delta: partnerPlace === 2 ? 3 : partnerPlace === 3 ? 2 : 1, order };
      // OpenGuanDan counts a failed Ace attempt only when the team playing
      // its A finishes first with the partner last (rules/RULES.md, D1).
      if (this.handLevel === 14 && winner === this.handDeclarer && partnerPlace === 4)
        this.failures[winner]++;
    }
  }

  // [team 0's level, team 1's level] from a message with selfRank and oppoRank.
  levels(msg) {
    const levels = [0, 0];
    levels[this.myPos % 2] = levelOf(msg.selfRank);
    levels[(this.myPos + 1) % 2] = levelOf(msg.oppoRank);
    return levels;
  }

  declarerOf(levels, level) {
    return this.lastWinner ?? (levels[this.myPos % 2] === level ? this.myPos % 2 : (this.myPos + 1) % 2);
  }

  // Match facts for a whole-match agent, added to a rebuilt game.
  matchFacts() {
    return {
      round: this.round,
      result: this.lastResult,
      failures: this.failures.slice(),
      tributes: this.tributes.map((t) => ({ ...t })),
    };
  }

  // Our engine's view at a tribute or return request: our hand (with ids
  // from handOf), the levels, the tribute so far, and the other hands filled
  // at random with the right sizes. Returns { g, hand }.
  tributeGame(msg, random) {
    const me = this.myPos,
      level = levelOf(msg.curRank),
      hand = handOf(msg.handCards);
    const sizes = [27, 27, 27, 27];
    for (const t of this.tributes)
      if (t.kind === "pay" || t.kind === "return") {
        sizes[t.from]--;
        sizes[t.to]++;
      }
    sizes[me] = hand.length;
    const mine = new Set(hand.map((c) => c.id));
    const pool = deck().filter((c) => !mine.has(c.id));
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    let k = 0;
    const hands = sizes.map((n, p) => (p === me ? sorted(hand, level) : sorted(pool.slice(k, (k += n)), level)));
    const levels = this.levels(msg);
    const g = new Game({ manualTribute: true });
    Object.assign(g, {
      phase: "tribute",
      level,
      levels,
      declarer: this.declarerOf(levels, level),
      hands,
      turn: me,
      order: [],
      trick: null,
      passes: 0,
      playedCards: [],
      ...this.matchFacts(),
    });
    return { g, hand };
  }

  // Our engine's view of the table for seat myPos at an "act" message of the
  // play stage. `random` fills the hidden hands. `stats` counts surprises.
  // `make` builds the empty game to fill (plain Game unless given).
  game(msg, random, stats, make = () => new Game({ manualTribute: true })) {
    const me = this.myPos,
      level = levelOf(msg.curRank);
    // Ids follow deck(): each code has copies 0 and 1. Our hand takes the
    // first copies, then the cards played this hand in order.
    const next = new Map();
    const take = (code) => {
      const k = next.get(code) ?? 0;
      next.set(code, k + 1);
      if (k > 1) throw Error(`Three copies of ${code}`);
      return cardOf(code, k);
    };
    const hand = msg.handCards.map(take);
    const played = this.plays.map(({ player, action }) => {
      const cards = action[2].map(take);
      let move = moveOf(action, cards, level);
      if (!move) {
        stats.unreadPlays++;
        move = { type: "Unknown", ranks: [], value: 0, bomb: 0, cards, as: cards, key: "?" };
      }
      return { player, move };
    });
    const rest = msg.publicInfo.map((x) => x.rest);
    if (rest.some((n, p) => n !== this.counts[p])) {
      stats.countMismatches++;
      this.counts = rest.slice();
    }
    const known = new Set(
      [...hand, ...played.flatMap((x) => x.move.cards)].map((c) => c.id),
    );
    const pool = deck().filter((c) => !known.has(c.id));
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    let k = 0;
    const hands = rest.map((n, p) => {
      if (p === me) return sorted(hand, level);
      const part = pool.slice(k, k + n);
      k += n;
      return sorted(part, level);
    });
    // OpenGuanDan's first lead after a return still carries the previous
    // hand's last play as greaterAction (benchmark/README.md, W2), so a lead
    // is recognised by the absence of PASS in the action list.
    const leading = !msg.actionList.some((a) => a[0] === "PASS");
    let trick = null,
      passes = 0;
    if (!leading) {
      const g = msg.greaterPos;
      const last = [...played].reverse().find((x) => x.player === g);
      if (!last) throw Error("No play by greaterPos this hand");
      trick = { player: g, move: last.move };
      passes = (me - g + 4) % 4 - 1;
    }
    const levels = this.levels(msg);
    const declarer = this.declarerOf(levels, level);
    const g = make();
    Object.assign(g, {
      phase: "playing",
      level,
      levels,
      declarer,
      hands,
      turn: me,
      order: this.order.slice(),
      trick,
      passes,
      playedCards: played,
      ...this.matchFacts(),
      lastActualMove: played.at(-1) ?? null,
      finishMoves: [0, 1, 2, 3].map((p) =>
        this.order.includes(p) ? ([...played].reverse().find((x) => x.player === p)?.move ?? null) : null,
      ),
    });
    return g;
  }
}

const readJson = (f) => JSON.parse(readFileSync(f, "utf8"));
const DANZERO = ".cache/benchmark/danzero-net.json";

// The empty table a netsearch seat fills: OpenGuanDan's rules, so simulated
// hands end and move the levels as they do in the benchmark.
export const openGuanDanGame = () => new CompetitionGame({ ruleset: "openguandan", manualTribute: true });

// DanZero's rank characters for a level given as a number or a string.
const RANK_CHARS = ["", "", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"];
const rankChar = (r) => (typeof r === "number" ? RANK_CHARS[r] : r);

// A seat for DanZero's network (danzero-port) or search on it (dzsearch:...).
function makeDanZeroSeat(spec, seed) {
  const search = spec.startsWith("dzsearch:") ? dzSearchFromSpec(spec.slice("dzsearch:".length), readJson) : null;
  // The network in Node, for DanZero's own choice over the platform's list
  // (danzero-port's every play, and the reading dzsearch plays when it keeps
  // DanZero's cards).
  if (!existsSync(DANZERO)) throw Error(`${DANZERO} not found: run sh benchmark/fetch.sh, then python3 ml/export_danzero.py`);
  const portNet = loadDanZero(readJson(DANZERO));
  const fill = seeded(seed ^ 0x5bd1e995);
  const draw = seeded(seed ^ 0x27d4eb2f);
  const randint = (n) => Math.floor(draw() * n);
  const state = new SeatState();
  let tributeResult = [];
  let announced = []; // this hand's plays and passes, for the network's record
  const stats = {
    agent: spec,
    decisions: 0,
    tribute: 0,
    back: 0,
    match: { exact: 0, "same-cards": 0, overlap: 0, none: 0 },
    leadPass: 0,
    unreadPlays: 0,
    countMismatches: 0,
  };
  if (search) stats.search = search.stats;
  function act(msg) {
    const list = msg.actionList;
    const m = { ...msg, curRank: rankChar(msg.curRank) };
    if (msg.stage === "tribute") {
      stats.tribute++;
      return Math.min(tributeIndex(m), list.length - 1);
    }
    if (msg.stage === "back") {
      stats.back++;
      const i = backIndex(m, state.myPos, tributeResult, randint);
      return i >= 0 ? i : 0;
    }
    stats.decisions++;
    if (list.length === 1) return 0;
    if (!search) {
      // DanZero's choice over the platform's own list, in its order.
      const g = state.game(msg, fill, stats);
      g.dzEvents = announced.slice();
      const v = dzValues(portNet, stateFeatures(g, state.myPos), list.map((a) => card2array(platformNums(a))));
      let best = 0;
      for (let k = 1; k < v.length; k++) if (v[k] > v[best]) best = k;
      stats.match.exact++;
      return best;
    }
    const g = state.game(msg, fill, stats, openGuanDanGame);
    g.dzEvents = announced.slice();
    const mv = search.play(g, state.myPos);
    // When search keeps DanZero's cards, play DanZero's own reading of them:
    // the first platform action with the highest value (a card set can be,
    // say, a full house or a bomb, and the platform lists both).
    const v = dzValues(portNet, stateFeatures(g, state.myPos), list.map((a) => card2array(platformNums(a))));
    let best = 0;
    for (let k = 1; k < v.length; k++) if (v[k] > v[best]) best = k;
    const cardsOf = (a) => (a[0] === "PASS" ? "PASS" : [...a[2]].sort().join(","));
    const mine = mv ? mv.cards.map(codeOf).sort().join(",") : "PASS";
    if (mine === cardsOf(list[best])) {
      stats.match.exact++;
      stats.keptDanZero = (stats.keptDanZero ?? 0) + 1;
      return best;
    }
    const r = indexOf(list, mv);
    stats.match[r.how]++;
    if (r.index >= 0) return r.index;
    const i = list.findIndex((a) => a[0] !== "PASS");
    return i >= 0 ? i : 0;
  }
  return {
    stats,
    state,
    handle(msg) {
      state.observe(msg);
      if (msg.type === "notify" && msg.stage === "tribute") tributeResult = msg.result;
      if (msg.type === "notify" && msg.stage === "beginning") announced = [];
      if (msg.type === "notify" && msg.stage === "play") announced.push({ pos: msg.curPos, nums: platformNums(msg.curAction) });
      return msg.type === "act" ? { actIndex: act(msg) } : {};
    },
  };
}

export function makeSeat(spec, seed) {
  if (spec === "danzero-port" || spec.startsWith("dzsearch:")) return makeDanZeroSeat(spec, seed);
  const search = spec.startsWith("netsearch:") ? netSearchFromSpec(spec.slice("netsearch:".length), readJson) : null;
  const whole = search ?? (spec.startsWith("neural2:") ? makeAgent2(loadNet2(readJson(spec.slice("neural2:".length)))) : null);
  // deep: weighs a hand by the match, so it needs the match rules in force.
  const make = search || spec.startsWith("deep") ? openGuanDanGame : undefined;
  const agent = whole ? whole.play : makeAgent(spec, seed);
  const aiRandom = seeded(seed ^ 0x9e3779b9);
  const fill = seeded(seed ^ 0x5bd1e995);
  const state = new SeatState();
  const stats = {
    agent: spec,
    decisions: 0,
    tribute: 0,
    back: 0,
    match: { exact: 0, "same-cards": 0, overlap: 0, none: 0 },
    leadPass: 0,
    unreadPlays: 0,
    countMismatches: 0,
  };
  if (search) stats.search = search.stats;
  const choose = (g, p) =>
    typeof agent === "function" ? agent(g, p) : chooseAI(g, p, agent, aiRandom);

  function act(msg) {
    const list = msg.actionList;
    if (whole && (msg.stage === "tribute" || msg.stage === "back")) {
      stats[msg.stage]++;
      const { g, hand } = state.tributeGame(msg, fill);
      // Our hand's cards for each code offered, so the choice is one of ours.
      const offered = new Set(list.map((a) => a[2][0]));
      const options = hand.filter((c) => offered.has(codeOf(c)));
      const card =
        msg.stage === "tribute"
          ? whole.tributeChoice(g, state.myPos, options)
          : whole.returnChoice(g, state.myPos, options);
      const i = list.findIndex((a) => a[2][0] === codeOf(card));
      return i >= 0 ? i : 0;
    }
    if (msg.stage === "tribute") {
      stats.tribute++;
      const level = levelOf(msg.curRank);
      const top = codeOf(defaultTributeChoice(null, state.myPos, tributeCandidates(handOf(msg.handCards), level)));
      const i = list.findIndex((a) => a[2][0] === top);
      return i >= 0 ? i : 0;
    }
    if (msg.stage === "back" && agent.returnChoice) {
      // An agent for single hands that plans which card it hands back.
      stats.back++;
      const { g, hand } = state.tributeGame(msg, fill);
      const offered = new Set(list.map((a) => a[2][0]));
      const card = agent.returnChoice(g, state.myPos, hand.filter((c) => offered.has(codeOf(c))));
      return list.findIndex((a) => a[2][0] === codeOf(card));
    }
    if (msg.stage === "back") {
      stats.back++;
      const level = levelOf(msg.curRank);
      const options = handOf(list.map((a) => a[2][0])).map((c, index) => ({ ...c, index }));
      return defaultReturnChoice({ level }, state.myPos, options).index;
    }
    stats.decisions++;
    if (list.length === 1) return 0;
    const g = state.game(msg, fill, stats, make);
    let m = choose(g, state.myPos);
    if (!m && !g.trick) {
      stats.leadPass++;
      m = null;
    }
    const r = indexOf(list, m);
    stats.match[r.how]++;
    if (r.index >= 0) return r.index;
    // Nothing matches: play the first non-pass action so the match goes on.
    const i = list.findIndex((a) => a[0] !== "PASS");
    return i >= 0 ? i : 0;
  }

  return {
    stats,
    state,
    handle(msg) {
      state.observe(msg);
      return msg.type === "act" ? { actIndex: act(msg) } : {};
    },
  };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { values } = parseArgs({
    options: { agent: { type: "string" }, seed: { type: "string" } },
  });
  process.chdir(fileURLToPath(new URL("..", import.meta.url)));
  const seat = makeSeat(values.agent, Number(values.seed));
  const lines = createInterface({ input: process.stdin });
  for await (const line of lines) {
    if (!line.trim()) continue;
    process.stdout.write(JSON.stringify(seat.handle(JSON.parse(line))) + "\n");
  }
  process.stderr.write(`SEATSTATS ${JSON.stringify(seat.stats)}\n`);
}
