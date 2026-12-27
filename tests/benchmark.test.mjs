// Tests for the OpenGuanDan benchmark (benchmark/). The comparisons with
// OpenGuanDan use its recorded behaviour in benchmark/fixtures/ (made by
// benchmark/capture.py), so these tests run offline and need neither
// OpenGuanDan nor the competition bots.

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { deck, moves, shuffled, sorted } from "../game/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { CompetitionGame, RULESETS, tributeCandidates } from "../rules/competition.mjs";
import { Game as FastGame, chooseAI, moves as fastMoves } from "../fast/dist/engine.js";
import {
  cardOf,
  codeOf,
  handOf,
  indexOf,
  levelOf,
  moveOf,
  rankCode,
  wireRank,
  wireType,
} from "../benchmark/wire.mjs";
import {
  candidateAgreement,
  differential,
  isStale,
  readRecording,
  replayMatch,
} from "../benchmark/compare.mjs";
import { makeSeat, openGuanDanGame } from "../benchmark/seat.mjs";
import { wilson } from "../benchmark/stats.mjs";
import { matchList, savedResults, savedStarts, summarise } from "../benchmark/run.mjs";
import { checkLevels, checkResults } from "../benchmark/levels.mjs";

const fixture = (name) => fileURLToPath(new URL(`../benchmark/fixtures/${name}`, import.meta.url));
const states = readRecording(fixture("ogd-states.json.gz")).states;
const log = readRecording(fixture("ogd-log.json.gz")).matches;
const wire = (m) => [wireType(m), wireRank(m), m.cards.map(codeOf)];

test("wire: every card of the two decks survives code and back", () => {
  const ids = new Set();
  for (const c of deck()) {
    const copy = Number(c.id.split("-")[0]);
    const back = cardOf(codeOf(c), copy);
    assert.deepEqual(back, { id: c.id, r: c.r, s: c.s });
    ids.add(back.id);
  }
  assert.equal(ids.size, 108);
  assert.deepEqual(handOf(["S2", "S2", "HR"]).map((c) => c.id), ["0-2-♠", "1-2-♠", "0-16"]);
});

test("wire: every move of random hands reads back as the same move", () => {
  const random = seeded(7);
  let n = 0;
  for (let i = 0; i < 40; i++) {
    const level = 2 + (i % 13);
    const hand = sorted(shuffled(random).slice(0, 27), level);
    for (const m of moves(hand, level, null)) {
      const back = moveOf(wire(m), m.cards, level);
      assert.ok(back, `${m.key} at level ${level}`);
      assert.equal(back.type, m.type);
      assert.equal(back.value, m.value);
      n++;
    }
  }
  assert.ok(n > 3000, `${n} moves`);
  assert.equal(rankCode(14), "A");
  assert.equal(levelOf("T"), 10);
});

test("wire: indexOf matches exactly, then by the same cards, then by overlap", () => {
  const level = 5;
  const [s2a, s2b, h2] = handOf(["S2", "S2", "H2"]);
  const pair = moveOf(["Pair", "2", ["S2", "S2"]], [s2a, s2b], level);
  const list = [
    ["PASS", "PASS", "PASS"],
    ["Pair", "2", ["S2", "H2"]],
    ["Pair", "2", ["S2", "S2"]],
  ];
  assert.deepEqual(indexOf(list, pair), { index: 2, how: "exact" });
  assert.deepEqual(indexOf(list, null), { index: 0, how: "exact" });
  assert.deepEqual(indexOf(list.slice(0, 2), pair), { index: 1, how: "overlap" });
  assert.deepEqual(indexOf([["Single", "2", ["H2"]]], pair), { index: -1, how: "none" });
  assert.deepEqual(indexOf([["Single", "2", ["H2"]]], null), { index: -1, how: "none" });
  // D16: OpenGuanDan reads three level cards and two wild hearts as a bomb.
  const cards = handOf(["S7", "S7", "C7", "H7", "H7"]);
  const fullHouse = moves(cards, 7, null, true).find((m) => m.type === "Full house");
  assert.ok(fullHouse);
  assert.deepEqual(indexOf([["Bomb", "7", ["H7", "S7", "C7", "H7", "S7"]]], fullHouse), {
    index: 0,
    how: "same-cards",
  });
  assert.ok(h2);
});

test("OpenGuanDan: every legal play it offers is legal for us, and ours differ only in D15 and D16", () => {
  const d = differential(states);
  assert.ok(d.plays >= 5900, `${d.plays} play states`);
  assert.equal(d.unreadable, 0);
  assert.deepEqual(d.ogdOnly, []);
  assert.deepEqual(d.oursOnly.unexplained, []);
  // D15: cards that make a straight flush are never a plain straight there;
  // D16: three level cards and two wild hearts are only a bomb there.
  for (const kind of Object.keys(d.oursOnly.explained))
    assert.ok(["Straight as StraightFlush", "ThreeWithTwo as Bomb"].includes(kind), kind);
  // W2: the first lead after a return still names the last hand's play.
  assert.ok(d.stale > 0 && d.stale < 100);
});

test("OpenGuanDan: stale leads are first leads of a hand", () => {
  const stale = states.filter((s) => s.stage === "play" && isStale(s));
  assert.ok(stale.length > 0);
  for (const s of stale) assert.equal(s.hand.length, 27);
});

test("OpenGuanDan: tribute and return choices match the openguandan ruleset", () => {
  const c = candidateAgreement(states);
  assert.ok(c.tribute >= 200 && c.back >= 200, JSON.stringify(c));
  assert.deepEqual(c.disagree, []);
});

test("OpenGuanDan: whole recorded matches replay identically under the openguandan ruleset", () => {
  assert.equal(log.length, 40);
  const hands = log.reduce((n, m) => n + m.hands.length, 0);
  assert.ok(hands > 500);
  let resists = 0,
    doubles = 0,
    aces = 0;
  for (const m of log)
    for (const h of m.hands) {
      if (h.events.some((e) => e.e === "resist")) resists++;
      if ((h.events.find((e) => e.e === "tribute-result")?.result ?? []).length === 2) doubles++;
      if (h.rank === "A") aces++;
    }
  // The recording covers resisting, double tribute and play at A.
  assert.ok(resists > 0 && doubles > 0 && aces > 0, { resists, doubles, aces });
  for (const [i, m] of log.entries()) assert.deepEqual(replayMatch(m), [], `match ${i}`);
});

test("OpenGuanDan: the replay check notices rule differences", () => {
  const problems = log.slice(0, 5).reduce((n, m) => n + replayMatch(m, "official").length, 0);
  assert.ok(problems > 10, `${problems}`);
});

// A short scripted hand for one seat: the messages OpenGuanDan sends.
function scriptedHand() {
  const random = seeded(3);
  const cards = shuffled(random);
  const hands = [0, 1, 2, 3].map((p) => sorted(cards.slice(27 * p, 27 * p + 27), 2));
  const codes = hands.map((h) => h.map(codeOf));
  const pass = ["PASS", "PASS", "PASS"];
  const info = (rest) => rest.map((r) => ({ rest: r, playArea: null }));
  const act = (handCodes, list, greaterPos, greaterAction, rest) => ({
    type: "act",
    stage: "play",
    handCards: handCodes,
    publicInfo: info(rest),
    selfRank: 0,
    oppoRank: 0,
    curRank: 0,
    curPos: -1,
    curAction: null,
    greaterPos,
    greaterAction,
    actionList: list,
    indexRange: list.length - 1,
  });
  return { hands, codes, pass, act };
}

test("seat: answers notifications with {} and picks a listed action", () => {
  const { hands, codes, pass, act } = scriptedHand();
  const seat = makeSeat("hard", 1);
  assert.deepEqual(seat.handle({ type: "notify", stage: "beginning", handCards: codes[0], myPos: 0 }), {});
  const leadList = moves(hands[0], 2, null).map(wire);
  const lead = act(codes[0], leadList, -1, [null, null, null], [27, 27, 27, 27]);
  // OpenGuanDan's ranks arrive as indexes (W1): index 0 is rank "2".
  lead.curRank = lead.selfRank = lead.oppoRank = "2";
  const r = seat.handle(lead);
  assert.ok(Number.isInteger(r.actIndex) && r.actIndex >= 0 && r.actIndex < leadList.length);
  assert.equal(seat.stats.match.exact, 1);
  // Seat 3 leads a pair; seat 0 must follow or pass.
  const pairs = moves(hands[3], 2, null).filter((m) => m.type === "Pair");
  const led = wire(pairs[0]);
  seat.handle({ type: "notify", stage: "play", curPos: 3, curAction: led, greaterPos: 3, greaterAction: led });
  const follow = [pass, ...moves(hands[0], 2, pairs[0]).map(wire)];
  const f = act(codes[0], follow, 3, led, [27, 27, 27, 25]);
  f.curRank = f.selfRank = f.oppoRank = "2";
  const r2 = seat.handle(f);
  assert.ok(r2.actIndex >= 0 && r2.actIndex < follow.length);
  assert.equal(seat.stats.match.exact, 2);
  assert.equal(seat.stats.countMismatches, 0);
  assert.equal(seat.stats.unreadPlays, 0);
});

test("seat: a lead that still names the last hand's play (W2) is played as a lead", () => {
  const { hands, codes, act } = scriptedHand();
  const seat = makeSeat("expert", 2);
  seat.handle({ type: "notify", stage: "beginning", handCards: codes[0], myPos: 0 });
  const list = moves(hands[0], 2, null).map(wire);
  const m = act(codes[0], list, 1, ["Single", "9", ["S9"]], [27, 27, 27, 27]);
  m.curRank = m.selfRank = m.oppoRank = "2";
  const r = seat.handle(m);
  assert.ok(r.actIndex >= 0 && r.actIndex < list.length);
  assert.equal(seat.stats.match.exact, 1);
});

test("seat: pays a top card as tribute and returns its weakest offered card", () => {
  const { hands, codes } = scriptedHand();
  const seat = makeSeat("hard", 3);
  seat.handle({ type: "notify", stage: "beginning", handCards: codes[0], myPos: 0 });
  const top = tributeCandidates(hands[0], 2);
  const tributeList = [...new Set(top.map(codeOf))].map((c) => ["tribute", "tribute", [c]]);
  const t = seat.handle({ type: "act", stage: "tribute", handCards: codes[0], curRank: "2", actionList: tributeList });
  assert.equal(tributeList[t.actIndex][2][0], codeOf(top[0]));
  const backList = ["D9", "S3", "HT"].map((c) => ["back", "back", [c]]);
  const b = seat.handle({ type: "act", stage: "back", handCards: codes[0], curRank: "2", actionList: backList });
  assert.equal(backList[b.actIndex][2][0], "S3");
});

// A hand played in our engine by the hard AI, told to seat 0 as OpenGuanDan
// would, up to seat 0's first real choice with `cardsLeft` cards or fewer.
// Returns the notifications so far and that act message, or null if the
// hand ends first.
function midHand(seed, cardsLeft) {
  const random = seeded(seed);
  const g = new FastGame({ random, manualTribute: true });
  g.deal();
  const pass = ["PASS", "PASS", "PASS"];
  const notes = [{ type: "notify", stage: "beginning", handCards: g.hands[0].map(codeOf), myPos: 0, curRank: "2", selfRank: "2", oppoRank: "2" }];
  while (g.phase === "playing") {
    const p = g.turn;
    if (p === 0 && g.hands[0].length <= cardsLeft && !(g.trick && g.trick.player === 2)) {
      const lead = !g.trick;
      const list = lead
        ? fastMoves(g.hands[0], g.level, null).map(wire)
        : [pass, ...fastMoves(g.hands[0], g.level, g.trick.move).map(wire)];
      if (list.length >= 3)
        return {
          notes,
          act: {
            type: "act",
            stage: "play",
            handCards: g.hands[0].map(codeOf),
            publicInfo: g.hands.map((h) => ({ rest: h.length, playArea: null })),
            selfRank: "2",
            oppoRank: "2",
            curRank: "2",
            curPos: -1,
            curAction: null,
            greaterPos: lead ? -1 : g.trick.player,
            greaterAction: lead ? null : wire(g.trick.move),
            actionList: list,
            indexRange: list.length - 1,
          },
        };
    }
    const m = chooseAI(g, p, "hard", random);
    if (m) {
      g.play(p, m.cards.map((c) => c.id), m.key);
      notes.push({ type: "notify", stage: "play", curPos: p, curAction: wire(m), greaterPos: p, greaterAction: wire(m) });
    } else {
      g.pass(p);
      notes.push({ type: "notify", stage: "play", curPos: p, curAction: pass, greaterPos: g.trick?.player ?? -1, greaterAction: null });
    }
  }
  return null;
}

const SEARCH = "netsearch:weights=models/match/ppo2.json,belief=models/match/belief.json,sampler=learned,budget=600,candidates=2,z=1";

// Seat 0's answers at the given positions, each from a fresh seat.
function answers(spec, seed, positions) {
  return positions.map(({ notes, act }) => {
    const seat = makeSeat(spec, seed);
    for (const n of notes) seat.handle(n);
    const r = seat.handle(act);
    return { index: r.actIndex, stats: seat.stats };
  });
}

const positions = [];
for (let seed = 1; positions.length < 4 && seed < 60; seed++) {
  const h = midHand(seed, 6);
  if (h) positions.push(h);
}

test("seat: netsearch rebuilds the table under OpenGuanDan's rules", () => {
  const g = openGuanDanGame();
  assert.ok(g instanceof CompetitionGame);
  assert.equal(g.rules, RULESETS.openguandan);
  assert.equal(g.manualTribute, true);
  assert.deepEqual(g.lastMoves, ["", "", "", ""]);
});

test("seat: netsearch searches late in a hand and never reads the randomly filled hands", () => {
  assert.equal(positions.length, 4);
  // Seats with other seeds fill the unseen hands differently; search deals
  // its own guesses, so its answers must not change.
  const runs = [1, 2, 3].map((seed) => answers(SEARCH, seed, positions));
  for (const run of runs.slice(1)) assert.deepEqual(run.map((r) => r.index), runs[0].map((r) => r.index));
  let completed = 0;
  for (const [i, r] of runs[0].entries()) {
    assert.ok(r.index >= 0 && r.index < positions[i].act.actionList.length);
    assert.equal(r.stats.match.exact, 1);
    assert.equal(r.stats.unreadPlays, 0);
    assert.equal(r.stats.countMismatches, 0);
    assert.equal(r.stats.search.decisions, 1);
    completed += r.stats.search.searched - r.stats.search.tooLong;
  }
  // With 6 cards or fewer, searches finish within the budget.
  assert.ok(completed >= 1, `${completed} completed searches`);
});

test("seat: endgame search 2 never reads the randomly filled hands", () => {
  const spec = "search:sampler=learned,belief=models/match/belief.json,z=1,margin=0,maxCards=20,returns=planned,worlds=20,positional=1";
  const runs = [1, 2, 3].map((seed) => answers(spec, seed, positions).map((r) => r.index));
  for (const run of runs.slice(1)) assert.deepEqual(run, runs[0]);
});

test("seat: the deep agents play and return as a seat, whatever fills the hidden hands", () => {
  const weights = "deep:weights=models/deep/weights.json";
  for (const spec of [
    `${weights},worlds=0`,
    `${weights},net=models/deep/refiner.json,belief=models/deep/belief-refined.json,candidates=8,worlds=32,first=8,deals=256`,
  ]) {
    // A seat's seed fills the hidden hands and draws the search's deals, so
    // only the agent that samples nothing must answer the same under every seed.
    const runs = [1, 2, 3].map((seed) => answers(spec, seed, positions));
    for (const r of runs.flat()) {
      assert.equal(r.stats.match.exact, 1);
      assert.equal(r.stats.countMismatches, 0);
    }
    const again = answers(spec, 1, positions);
    assert.deepEqual(again.map((r) => r.index), runs[0].map((r) => r.index));
    if (spec.endsWith("worlds=0")) for (const run of runs) assert.deepEqual(run.map((r) => r.index), runs[0].map((r) => r.index));
  }
  // It hands back the card whose loss leaves the best plan. Here the two
  // lowest cards on offer belong to a straight, and the ten stands alone.
  const cards = ["S3", "H4", "D5", "C6", "S7", "ST", "HK", "DK"];
  const back = { type: "act", stage: "back", handCards: cards, curRank: "2", actionList: ["S3", "H4", "ST"].map((c) => ["back", "back", [c]]) };
  const returned = (spec) => {
    const seat = makeSeat(spec, 1);
    seat.handle({ type: "notify", stage: "beginning", handCards: cards, myPos: 0 });
    return back.actionList[seat.handle(back).actIndex][2][0];
  };
  assert.equal(returned(`${weights},worlds=0`), "ST");
  assert.equal(returned("hard"), "S3");
});

test("seat: netsearch with search switched off answers as the network alone", () => {
  const off = answers(SEARCH + ",maxCards=0", 1, positions);
  const net = answers("neural2:models/match/ppo2.json", 1, positions);
  assert.deepEqual(off.map((r) => r.index), net.map((r) => r.index));
  for (const r of off) assert.equal(r.stats.search.searched, 0);
});

test("stats: Wilson intervals", () => {
  const close = (a, b) => assert.ok(Math.abs(a - b) < 5e-4, `${a} vs ${b}`);
  const half = wilson(50, 100);
  assert.equal(half.rate, 0.5);
  close(half.low, 0.4038);
  close(half.high, 0.5962);
  const none = wilson(0, 10);
  assert.equal(none.low, 0);
  close(none.high, 0.2775);
  const all = wilson(10, 10);
  close(all.low, 0.7225);
  assert.equal(all.high, 1);
  assert.deepEqual(wilson(0, 0), { rate: null, low: 0, high: 1 });
  assert.throws(() => wilson(3, 2));
});

test("run: each deal is played from both sides on the same table seed", () => {
  const config = { seed: 100, pairings: [{ agent: "hard", opponent: "bot:ai1", seeds: 2 }] };
  const bots = { ai1: { dir: "rl-frame/wintest/ai1", clients: ["client0.py", "client2.py"] } };
  const list = matchList(config, { cache: "/cache", bots });
  assert.deepEqual(list.map((m) => [m.seed, m.side]), [[101, "A"], [101, "B"], [102, "A"], [102, "B"]]);
  const isOurs = (s) => s.cmd.some((x) => x.endsWith("seat.mjs"));
  assert.deepEqual(list[0].seats.map(isOurs), [true, false, true, false]);
  assert.deepEqual(list[1].seats.map(isOurs), [false, true, false, true]);
  const bot = list[0].seats[1].cmd;
  assert.equal(bot[0], "python3");
  assert.ok(bot.includes("/cache/guandan_mcc/rl-frame/wintest/ai1"));
  assert.ok(bot.includes("client0.py"));
  assert.ok(list[0].seats[3].cmd.includes("client2.py"));
});

test("run: wins are counted for our team on each side, with the seat check for mirrors", () => {
  const config = {
    seed: 0,
    pairings: [
      { agent: "hard", opponent: "agent:expert", seeds: 2 },
      { agent: "hard", opponent: "agent:hard", seeds: 2 },
    ],
  };
  const list = matchList(config, { cache: "/c", bots: {} });
  assert.equal(list.length, 4 + 2);
  const winners = [0, 0, 1, 1, 0, 1];
  const results = list.map((m, i) => ({ id: m.id, winner: winners[i], hands: [1, 2], resets: 0, seconds: [1, 2, 3, 4], seats: [] }));
  results[3] = { id: list[3].id, error: "timeout" };
  const [a, b] = summarise(config, list, results);
  // Side A wins with team 0, side B with team 1.
  assert.equal(a.matches, 3);
  assert.equal(a.wins, 1 + 0 + 0);
  assert.deepEqual(a.seedPairs, { both: 0, split: 1, neither: 0 });
  assert.equal(a.errors.length, 1);
  assert.ok(!a.seatCheck);
  assert.equal(a.seconds, 30);
  assert.deepEqual([b.seatCheck.matches, b.seatCheck.team0Wins], [2, 1]);
});

test("run: a pairing that could not play a single match is an error, not a result", () => {
  const dir = mkdtempSync(join(tmpdir(), "setup-test-"));
  try {
    const out = join(dir, "x.json"),
      config = join(dir, "config.json");
    writeFileSync(config, JSON.stringify({ seed: 0, pairings: [{ agent: "neural2:missing.json", opponent: "agent:hard", seeds: 1 }] }));
    // A table that only deals: the seats stop at their missing network.
    const engine = join(dir, "cache/OpenGuanDan/guandan-java/engine");
    mkdirSync(engine, { recursive: true });
    writeFileSync(join(engine, "table.py"), [
      "class Table:",
      "    def add_player(self, name, seat): pass",
      "    def start(self): return [(0, {'type': 'notify', 'stage': 'beginning', 'handCards': [], 'myPos': 0})]",
    ].join("\n"));
    const r = spawnSync(process.execPath, ["benchmark/run.mjs", "--config", config, "--cache", join(dir, "cache"), "--jobs", "1", "--resume", "--out", out], {
      cwd: fileURLToPath(new URL("..", import.meta.url)),
      encoding: "utf8",
    });
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /No match could be played: neural2:missing.json/);
    assert.equal(existsSync(out), false);
    const partial = readFileSync(join(dir, "x.partial.jsonl"), "utf8");
    assert.ok(!partial.includes('"id"'), partial);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("run: a resumed run keeps each saved match once and drops a line cut off by a stop", () => {
  const config = { seed: 0, pairings: [{ agent: "hard", opponent: "agent:expert", seeds: 2 }] };
  const list = matchList(config, { cache: "/c", bots: {} });
  const dir = mkdtempSync(join(tmpdir(), "resume-test-"));
  try {
    const file = join(dir, "run.partial.jsonl");
    assert.deepEqual(savedResults(file, list), []);
    const line = (id, winner) => JSON.stringify({ id, winner, hands: [1], resets: 0, seconds: [1] });
    // Saved out of order, one match twice, one not in the list, a blank line
    // and a last line cut off.
    // A match whose seat was cut off is not a result either.
    const cutOff = JSON.stringify({ id: list[1].id, winner: null, error: "seat 1 gave no answer within 900 s" });
    const lines = [cutOff, line(list[2].id, 1), line(list[0].id, 0), line(list[0].id, 1), line("other | seed 9 | side A", 0)];
    writeFileSync(file, [...lines, "", `{"id":"${list[1].id}`].join("\n"));
    const saved = savedResults(file, list);
    assert.deepEqual(saved.map((r) => [r.id, r.winner]), [[list[2].id, 1], [list[0].id, 0]]);
    // Each start is kept beside the matches, unless its line was cut off.
    writeFileSync(file, ['{"started":"x","software":{"repository":"a"}}', lines[1], '{"started":"y","softw'].join("\n"));
    assert.deepEqual(savedStarts(file).map((s) => s.software.repository), ["a"]);
    assert.equal(savedResults(file, list).length, 1);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("bothost: hosts a bot written against the competition's client and relays its answers", () => {
  const dir = mkdtempSync(join(tmpdir(), "bothost-test-"));
  try {
    writeFileSync(
      join(dir, "client.py"),
      [
        "import json",
        "from ws4py.client.threadedclient import WebSocketClient",
        "class FakeBot(WebSocketClient):",
        "    def received_message(self, message):",
        "        msg = json.loads(str(message))",
        "        print('noise on stdout must not reach the protocol')",
        "        if msg['type'] == 'act':",
        "            self.send(json.dumps({'actIndex': msg['indexRange']}))",
        "",
      ].join("\n"),
    );
    const input = [
      { type: "notify", stage: "beginning", handCards: ["S2"], myPos: 1 },
      { type: "act", stage: "play", indexRange: 3, actionList: [] },
    ]
      .map((m) => JSON.stringify(m))
      .join("\n");
    const host = fileURLToPath(new URL("../benchmark/bothost.py", import.meta.url));
    const r = spawnSync("python3", ["-I", host, "--dir", dir, "--client", "client.py", "--seed", "1"], {
      input: input + "\n",
      cwd: dir,
      encoding: "utf8",
    });
    assert.equal(r.status, 0, r.stderr);
    assert.deepEqual(r.stdout.trim().split("\n").map((l) => JSON.parse(l)), [{}, { actIndex: 3 }]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("bothost: rewrites OpenGuanDan's messages into the platform's form (W1, W2, W3, W5)", () => {
  const host = fileURLToPath(new URL("../benchmark/", import.meta.url));
  const run = (message) => {
    const code = [
      "import sys, json",
      `sys.path.insert(0, ${JSON.stringify(host)})`,
      "import bothost",
      "print(json.dumps(bothost.platform_message(json.loads(sys.stdin.read()))))",
    ].join("\n");
    const r = spawnSync("python3", ["-I", "-c", code], { input: JSON.stringify(message), encoding: "utf8" });
    assert.equal(r.status, 0, r.stderr);
    return JSON.parse(r.stdout);
  };
  const fk = ["FourKings", "B", ["SB", "SB", "HR", "HR"]];
  const pass = ["PASS", "PASS", "PASS"];
  // W1: the opening notice's numeric levels become rank strings.
  assert.deepEqual(run({ type: "notify", stage: "beginning", handCards: [], myPos: 0, curRank: 2, selfRank: 14, oppoRank: 10 }), {
    type: "notify", stage: "beginning", handCards: [], myPos: 0, curRank: "2", selfRank: "A", oppoRank: "T",
  });
  // W5 in an answer: the four jokers become a bomb of rank JOKER; the list keeps its order.
  const answer = run({
    type: "act", stage: "play", curRank: "5", curPos: 1, curAction: ["Single", "4", ["S4"]], greaterPos: 1,
    greaterAction: ["Single", "4", ["S4"]], actionList: [pass, fk, ["Single", "6", ["S6"]]], indexRange: 2,
    publicInfo: [{ rest: 27, playArea: null }, { rest: 26, playArea: ["Single", "4", ["S4"]] }],
  });
  assert.deepEqual(answer.actionList, [pass, ["Bomb", "JOKER", fk[2]], ["Single", "6", ["S6"]]]);
  assert.equal(answer.greaterPos, 1);
  assert.deepEqual(answer.greaterAction, ["Single", "4", ["S4"]]);
  // W2 and W3: a lead carries no current or greatest action, stale or empty.
  for (const stale of [[null, null, null], ["Single", "6", ["S6"]]]) {
    const lead = run({
      type: "act", stage: "play", curRank: "5", curPos: 2, curAction: stale, greaterPos: 2, greaterAction: stale,
      actionList: [["Single", "3", ["S3"]], fk], indexRange: 1, publicInfo: [{ rest: 27, playArea: [null, null, null] }],
    });
    assert.deepEqual([lead.curPos, lead.curAction, lead.greaterPos, lead.greaterAction], [-1, null, -1, null]);
    assert.equal(lead.publicInfo[0].playArea, null);
    assert.deepEqual(lead.actionList[1], ["Bomb", "JOKER", fk[2]]);
  }
  // W5 in a notice of someone else's play.
  assert.deepEqual(run({ type: "notify", stage: "play", curPos: 3, curAction: fk, greaterPos: 3, greaterAction: fk }), {
    type: "notify", stage: "play", curPos: 3, curAction: ["Bomb", "JOKER", fk[2]], greaterPos: 3, greaterAction: ["Bomb", "JOKER", fk[2]],
  });
  // Tribute and return choices carry no play either.
  const back = run({ type: "act", stage: "back", curRank: "3", curPos: -1, curAction: null, greaterPos: 2, greaterAction: ["Single", "6", ["S6"]], actionList: [["back", "back", ["S3"]]], indexRange: 0 });
  assert.deepEqual([back.curPos, back.curAction, back.greaterPos, back.greaterAction], [-1, null, -1, null]);
});

test("levels: every recorded match's levels follow the seat's rules", () => {
  // The step 2 baseline and seat check, and the step 4 agents' runs, as
  // recorded by OpenGuanDan.
  const files = [["baseline", 5958, 14], ["seatcheck", 800, 2], ["step4", 1799, 1], ["step4-pilot", 1799, 0]];
  for (const [name, matches, resets] of files) {
    const path = fileURLToPath(new URL(`../results/benchmark/${name}.json`, import.meta.url));
    const r = checkResults(JSON.parse(readFileSync(path, "utf8")));
    assert.equal(r.matches, matches, name);
    assert.equal(r.resets, resets, name);
    assert.deepEqual(r.bad, [], name);
  }
  // A changed level, a missed reset and play after passing A are caught.
  const hand = (order, rank) => ({ order, rank });
  const ok = { resets: 0, hands: [hand([0, 2, 1, 3], "2"), hand([0, 1, 2, 3], "5"), hand([1, 3, 0, 2], "7")] };
  assert.deepEqual(checkLevels(ok).problems, []);
  assert.equal(checkLevels({ ...ok, hands: [...ok.hands.slice(0, 2), hand([1, 3, 0, 2], "8")] }).problems.length, 1);
  assert.equal(checkLevels({ ...ok, resets: 1 }).problems.length, 1);
  // Team 0 climbs to A, fails four times (partner last) and goes back to 2.
  const toAce = [hand([0, 2, 1, 3], "2"), hand([0, 2, 1, 3], "5"), hand([0, 2, 1, 3], "8"), hand([0, 2, 1, 3], "J")];
  const fail = hand([0, 1, 3, 2], "A");
  const reset = { resets: 1, hands: [...toAce, fail, fail, fail, fail, hand([1, 3, 0, 2], "2")] };
  assert.deepEqual(checkLevels(reset).problems, []);
  assert.equal(checkLevels(reset).resets, 1);
  const passed = { resets: 0, hands: [...toAce, hand([0, 2, 1, 3], "A"), hand([0, 2, 1, 3], "A")] };
  assert.match(checkLevels(passed).problems[0], /passes A/);
});
