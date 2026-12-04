// Self-play data for the learned agent (one "actor" process).
//
//   node agents/selfplay.mjs --weights net.json --hands 500 --seed 10000000 \
//        --epsilon 0.05 --out batch.bin [--opponents hard,expert --mix 0.2]
//        [--takeover Infinity] [--takeover-plays 3]
//
// Plays whole hands with the current network in every seat (with epsilon-random
// exploration) and writes one training sample per real decision:
//   state (STATE_DIM bytes), action (ACTION_DIM bytes), return (float32),
// where features are stored as round(value * 255) and the return is the hand's
// final result for the deciding player's team: +levels won or -levels lost, / 3.
// This is the Deep Monte Carlo target used by DouZero: no bootstrapping, the
// network simply learns to predict how the hand ends after each move.
//
// The level rank is random (2..A) so the agent learns every level. With --mix,
// that share of hands puts a built-in AI on the second team (its moves are not
// recorded). With --takeover, the network lets its partner keep a winning trick
// unless taking over is expected to gain more than that many levels; with
// --takeover-plays it takes over only with a play that leaves that many plays
// or fewer to finish (see neuralPolicy). A forced pass is not a choice, so it
// is not recorded.

import { writeFileSync, readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { Game, chooseAI } from "../game/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { loadNet, neuralPolicy } from "./neural.mjs";
import { ACTION_DIM, STATE_DIM } from "./features.mjs";

export function playOne(seed, policies, level, aiRandom) {
  const g = new Game({ random: seeded(seed), manualTribute: true });
  g.levels = [level, level];
  g.deal();
  let steps = 0;
  while (g.phase === "playing" && steps++ < 3000) {
    const p = g.turn,
      ai = policies[p % 2],
      m = typeof ai === "function" ? ai(g, p) : chooseAI(g, p, ai, aiRandom);
    if (m)
      g.play(
        p,
        m.cards.map((c) => c.id),
        m.key,
      );
    else g.pass(p);
  }
  if (!["round-over", "game-over"].includes(g.phase))
    throw Error("Hand did not finish: " + seed);
  return g.result;
}

function args() {
  const a = {};
  const v = process.argv.slice(2);
  for (let i = 0; i < v.length; i += 2) a[v[i].replace(/^--/, "")] = v[i + 1];
  return a;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const a = args();
  const hands = Number(a.hands || 100),
    seed0 = Number(a.seed || 1e7),
    epsilon = Number(a.epsilon ?? 0.05),
    mix = Number(a.mix || 0),
    opponents = (a.opponents || "hard,expert").split(","),
    takeover = a.takeover === undefined ? undefined : Number(a.takeover),
    takeoverPlays =
      a["takeover-plays"] === undefined
        ? undefined
        : Number(a["takeover-plays"]);
  const net = loadNet(JSON.parse(readFileSync(a.weights, "utf8")));
  const rand = seeded(seed0 ^ 0x5bd1e995);
  const record = [];
  const rows = [];
  const self = neuralPolicy(net, {
    epsilon,
    random: rand,
    record,
    takeover,
    takeoverPlays,
  });
  let wins = 0,
    samples = 0;
  const chunks = [];
  for (let i = 0; i < hands; i++) {
    const seed = seed0 + i,
      level = 2 + Math.floor(rand() * 13),
      vsBuiltIn = rand() < mix,
      opponent = opponents[Math.floor(rand() * opponents.length)];
    record.length = 0;
    const policies = vsBuiltIn ? [self, opponent] : [self, self];
    const r = playOne(seed, policies, level, rand);
    rows.push({ seed, level, winner: r.winner, delta: r.delta, vsBuiltIn });
    if (r.winner === 0) wins++;
    const bytes = STATE_DIM + ACTION_DIM + 4;
    const buf = Buffer.alloc(record.length * bytes);
    record.forEach((x, k) => {
      const o = k * bytes;
      for (let j = 0; j < STATE_DIM; j++) buf[o + j] = Math.round(x.s[j] * 255);
      for (let j = 0; j < ACTION_DIM; j++)
        buf[o + STATE_DIM + j] = Math.round(x.a[j] * 255);
      const ret = (x.p % 2 === r.winner ? 1 : -1) * (r.delta / 3);
      buf.writeFloatLE(ret, o + STATE_DIM + ACTION_DIM);
    });
    samples += record.length;
    chunks.push(buf);
  }
  writeFileSync(a.out, Buffer.concat(chunks));
  console.log(JSON.stringify({ hands, samples, team0WinRate: wins / hands }));
}
