// Self-play data on whole matches (one "actor" process), features version 2.
//
//   node agents/matchplay.mjs --weights net.json --matches 20 --seed 20000000 \
//        --epsilon 0.05 --out batch.bin [--ruleset official] [--max-hands 80]
//        [--opponents hard,expert --mix 0.2]
//
// Plays whole matches, from both teams on level 2 until a team passes A (or
// --max-hands hands), under a ruleset of rules/competition.mjs, with the
// network choosing every play, tribute card and return in all four seats
// (epsilon-random exploration). With --mix, that share of matches puts a
// built-in AI on the second team (its choices are not recorded): a level of
// the web game (hard, expert) or danzero, DanZero's published network
// (agents/dzsearch.mjs makeDanZeroAgent, its weights read from the
// benchmark cache).
//
// One record per real choice (SAMPLE_BYTES bytes, little-endian):
//   state   STATE_DIM bytes   features version 2, round(value * 255)
//   action  ACTION_DIM bytes  the chosen action, round(value * 255)
//   kind    1 byte            0 play, 1 return, 2 tribute
//   hand    float32           this hand's result for the chooser's team
//                             (handValue below): the change in its lead
//                             in levels, / 3
//   match   float32           the match's result for that team: +1, -1, or 0
//                             for a draw (equal levels at the hand limit)
//   after   uint16            hands played after this one in the match
// ml/train_match.py turns hand, match and after into the training target.
//
// With --temperature t (the PPO stage, ml/train_ppo.py), choices are sampled
// with probability proportional to exp(score / t) and each record instead
// holds every option, so the learner can compute the policy's probabilities:
//   options uint16, pick uint16, logp float32 (log-probability of the pick),
//   kind uint8, team uint8, ends uint8 (bit 0: the team's last choice of the
//   hand, bit 1: of the match), hand float32, match float32 (as above),
//   match index uint32 (within this file), then the state (STATE_DIM bytes)
//   and each option's action (ACTION_DIM bytes each), the pick among them.
//
// A summary line of JSON goes to stdout.

import { writeFileSync, readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { chooseAI } from "../fast/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { CompetitionGame, defaultReturnChoice, matchResult } from "../rules/competition.mjs";
import { ACTION_DIM, STATE_DIM } from "./features2.mjs";
import { loadNet2, makeAgent2 } from "./neural2.mjs";
import { cardNum } from "./danzero.mjs";
import { makeDanZeroAgent, startDzServer } from "./dzsearch.mjs";

export const SAMPLE_BYTES = STATE_DIM + ACTION_DIM + 1 + 4 + 4 + 2;
export const PPO_HEADER_BYTES = 2 + 2 + 4 + 1 + 1 + 1 + 4 + 4 + 4;

// A hand's result for team t, in levels / 3: how much the hand changed the
// team's lead (its level minus the other team's). Usually that is the levels
// the winners climbed, but not at the Ace stage: a team on A that wins
// without passing A climbs nothing, and a team sent back from A to 2 loses
// up to 12 levels at once. The hand that passes A counts as a climb of its
// usual size. Over a match the values add up to the final lead, plus the
// passing hand's climb, divided by 3.
export function handValue(result, before, after, t) {
  const o = 1 - t;
  let d = after[t] - before[t] - (after[o] - before[o]);
  if (result.gameWon) d += t === result.winner ? result.delta : -result.delta;
  return d === 0 ? 0 : d / 3; // never -0
}

// Plays one match. teams[t] is { play, tributeChoice, returnChoice } or the
// name of a built-in level, which pays and returns tribute as the web game
// does. onHand(result, hands, before, after) is called after every hand,
// with both teams' levels before and after it. Returns the match's
// winner (0, 1, or null for a draw), how it was decided ("A" or "level"),
// the number of hands and the final levels.
export function playMatch(seed, teams, { ruleset = "official", maxHands = 80, aiRandom, onHand } = {}) {
  const agentOf = (p) => teams[p % 2];
  const g = new CompetitionGame({
    ruleset,
    random: seeded(seed),
    tributeChoice: (game, p, options) => {
      const a = agentOf(p);
      return typeof a === "string" ? options[0] : a.tributeChoice(game, p, options);
    },
    returnChoice: (game, p, options) => {
      const a = agentOf(p);
      return typeof a === "string"
        ? defaultReturn(game, options)
        : a.returnChoice(game, p, options);
    },
  });
  let hands = 0;
  while (hands < maxHands && g.phase !== "game-over") {
    const before = [...g.levels];
    g.deal();
    hands++;
    // Every play and pass of the hand, for agents that keep the platform's
    // record of the hand (agents/danzero.mjs).
    g.dzEvents = [];
    let steps = 0;
    while (g.phase === "playing" && steps++ < 3000) {
      const p = g.turn,
        a = agentOf(p),
        m = typeof a === "string" ? chooseAI(g, p, a, aiRandom) : a.play(g, p);
      if (m)
        g.play(
          p,
          m.cards.map((c) => c.id),
          m.key,
        );
      else g.pass(p);
      g.dzEvents.push({ pos: p, nums: m ? m.cards.map(cardNum) : [] });
    }
    if (!["round-over", "game-over"].includes(g.phase))
      throw Error(`Hand did not finish: match ${seed}, hand ${hands}`);
    onHand?.(g.result, hands, before, [...g.levels]);
  }
  const r = matchResult(g);
  return { winner: r.winner, by: r.by, hands, levels: [...g.levels] };
}

const defaultReturn = (game, options) => defaultReturnChoice(game, null, options);

export function ppoRecords(record, perHand, result, matchIndex) {
  const lastOfMatch = [-1, -1];
  record.forEach((x, k) => (lastOfMatch[x.p % 2] = k));
  const parts = [];
  // extra[k]: results of later hands in which the same team had no choice to
  // record, carried by its last choice before them (in 3,154 hands checked, every
  // team had at least one choice). A hand before a team's first choice has
  // no choice to credit and is left out.
  const extra = new Map(),
    last = [-1, -1];
  for (const { start, end, value } of perHand) {
    const had = [false, false];
    for (let k = start; k < end; k++) {
      last[record[k].p % 2] = k;
      had[record[k].p % 2] = true;
    }
    for (const t of [0, 1]) if (!had[t] && last[t] >= 0) extra.set(last[t], (extra.get(last[t]) ?? 0) + value[t]);
  }
  for (const { start, end, value } of perHand) {
    const lastOfHand = [-1, -1];
    for (let k = start; k < end; k++) lastOfHand[record[k].p % 2] = k;
    for (let k = start; k < end; k++) {
      const x = record[k],
        team = x.p % 2,
        n = x.acts.length;
      const buf = Buffer.alloc(PPO_HEADER_BYTES + STATE_DIM + n * ACTION_DIM);
      let o = 0;
      buf.writeUInt16LE(n, o);
      buf.writeUInt16LE(x.pick, (o += 2));
      buf.writeFloatLE(x.logp, (o += 2));
      buf[(o += 4)] = x.kind;
      buf[++o] = team;
      buf[++o] = (k === lastOfHand[team] ? 1 : 0) | (k === lastOfMatch[team] ? 2 : 0);
      buf.writeFloatLE(value[team] + (extra.get(k) ?? 0), ++o);
      buf.writeFloatLE(result.winner === null ? 0 : team === result.winner ? 1 : -1, (o += 4));
      buf.writeUInt32LE(matchIndex, (o += 4));
      o += 4;
      for (let j = 0; j < STATE_DIM; j++) buf[o++] = Math.round(x.s[j] * 255);
      for (const act of x.acts) for (let j = 0; j < ACTION_DIM; j++) buf[o++] = Math.round(act[j] * 255);
      parts.push(buf);
    }
  }
  return Buffer.concat(parts);
}

function args() {
  const a = {};
  const v = process.argv.slice(2);
  for (let i = 0; i < v.length; i += 2) a[v[i].replace(/^--/, "")] = v[i + 1];
  return a;
}

export function runActor(a) {
  const matches = Number(a.matches ?? 10),
    seed0 = Number(a.seed ?? 2e7),
    epsilon = Number(a.epsilon ?? 0.05),
    mix = Number(a.mix ?? 0),
    maxHands = Number(a["max-hands"] ?? 80),
    ruleset = a.ruleset ?? "official",
    opponents = (a.opponents ?? "hard,expert").split(",");
  const net = loadNet2(typeof a.weights === "string" ? JSON.parse(readFileSync(a.weights, "utf8")) : a.weights);
  const rand = seeded(seed0 ^ 0x5bd1e995);
  const record = [];
  const temperature = a.temperature === undefined ? null : Number(a.temperature);
  const self = makeAgent2(net, { epsilon, temperature, random: rand, record });
  const dz = opponents.includes("danzero")
    ? makeDanZeroAgent(startDzServer({ model: a["danzero-model"] ?? ".cache/benchmark/Danzero_plus/wintest/danzero/q_network.ckpt" }), seeded(seed0 ^ 0x27d4eb2f))
    : null;
  const opponentOf = (name) => (name === "danzero" ? dz : name);
  const chunks = [];
  let samples = 0,
    hands = 0,
    team0 = 0,
    draws = 0,
    finished = 0;
  const versus = {}; // opponent -> { matches, wins } over the matches with --mix
  const t0 = Date.now();
  for (let i = 0; i < matches; i++) {
    const seed = seed0 + i,
      vsBuiltIn = rand() < mix,
      opponent = opponents[Math.floor(rand() * opponents.length)];
    const teams = vsBuiltIn ? [self, opponentOf(opponent)] : [self, self];
    const perHand = []; // [{ start, end, value: [team 0's, team 1's] }]
    let start = 0;
    record.length = 0;
    const result = playMatch(seed, teams, {
      ruleset,
      maxHands,
      aiRandom: rand,
      onHand: (r, _, before, after) => {
        perHand.push({ start, end: record.length, value: [0, 1].map((t) => handValue(r, before, after, t)) });
        start = record.length;
      },
    });
    hands += result.hands;
    if (result.winner === 0) team0++;
    if (vsBuiltIn) {
      const v = (versus[opponent] ??= { matches: 0, wins: 0 });
      v.matches++;
      if (result.winner === 0) v.wins++;
    }
    if (result.winner === null) draws++;
    if (result.by === "A") finished++;
    if (temperature) {
      chunks.push(ppoRecords(record, perHand, result, i));
      samples += record.length;
      continue;
    }
    const buf = Buffer.alloc(record.length * SAMPLE_BYTES);
    perHand.forEach(({ start, end, value }, h) => {
      for (let k = start; k < end; k++) {
        const x = record[k],
          team = x.p % 2,
          o = k * SAMPLE_BYTES;
        for (let j = 0; j < STATE_DIM; j++) buf[o + j] = Math.round(x.s[j] * 255);
        for (let j = 0; j < ACTION_DIM; j++) buf[o + STATE_DIM + j] = Math.round(x.a[j] * 255);
        let q = o + STATE_DIM + ACTION_DIM;
        buf[q++] = x.kind;
        buf.writeFloatLE(value[team], q);
        q += 4;
        buf.writeFloatLE(result.winner === null ? 0 : team === result.winner ? 1 : -1, q);
        q += 4;
        buf.writeUInt16LE(Math.min(perHand.length - 1 - h, 65535), q);
      }
    });
    samples += record.length;
    chunks.push(buf);
  }
  const data = Buffer.concat(chunks);
  if (a.out) writeFileSync(a.out, data);
  dz?.server.close();
  return {
    summary: {
      matches,
      hands,
      samples,
      team0Wins: team0,
      versus,
      draws,
      finished,
      seconds: (Date.now() - t0) / 1000,
    },
    data,
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { summary } = runActor(args());
  console.log(JSON.stringify(summary));
}
