// Checks that fast/dist plays exactly like game/dist.
//
//   node fast/verify.mjs [--positions 1000000] [--matches 25] [--seed 1]
//                        [--out results/fast/verify.json]
//
// 1. Random positions: moves() from both engines on random hands of 1 to 81
//    cards (81 is the most unseen cards the Expert AI ever passes to moves()),
//    at random levels, leading or answering a random play, with and without
//    `exact`. The two lists must be deeply equal: the same moves, in the same
//    order, with the same cards, wild-card readings (`as`) and keys.
// 2. Whole matches: every pairing of the four built-in levels plays matches
//    of up to 30 deals under each engine, from the same seeds, with automatic
//    tribute. Every play, every log line, every hand result and the final
//    scorebook must be identical.
// 3. Real positions: at every turn of those matches, moves() for the player's
//    hand and for the cards it cannot see must agree too.
//
// Any disagreement is listed (up to 20) and the script exits with code 1.

import { writeFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { createHash } from "node:crypto";
import { execSync } from "node:child_process";
import * as slow from "../game/dist/engine.js";
import * as fast from "./dist/engine.js";
import { unseenCards } from "../game/dist/expert-ai.js";
import { seeded } from "../game/ai/arena.mjs";

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
};
const POSITIONS = Number(opt("positions", 1_000_000));
const MATCHES = Number(opt("matches", 25));
const SEED = Number(opt("seed", 1));
const OUT = opt("out", "results/fast/verify.json");
const LEVELS = ["easy", "normal", "hard", "expert"];

const problems = [];
const note = (what) => {
  if (problems.length < 20) problems.push(what);
};
const timing = { slowMs: 0, fastMs: 0 };

function compareMoves(hand, level, previous, exact, where) {
  let t = performance.now();
  const a = slow.moves(hand, level, previous, exact);
  timing.slowMs += performance.now() - t;
  t = performance.now();
  const b = fast.moves(hand, level, previous, exact);
  timing.fastMs += performance.now() - t;
  if (!isDeepStrictEqual(a, b))
    note({
      where,
      level,
      exact,
      hand: hand.map((c) => c.id),
      previous: previous?.key ?? null,
      slow: a.length,
      fast: b.length,
    });
  return a.length;
}

// ---------- 1. random positions ----------
function randomPositions() {
  const random = seeded(SEED);
  let found = 0;
  const bySize = { "1-5": 0, "6-15": 0, "16-27": 0, "28-81": 0 };
  for (let i = 0; i < POSITIONS; i++) {
    const cards = slow.shuffled(random);
    // Mostly hand-sized, a fifth unseen-sized (28 to 81 cards).
    const size =
      random() < 0.8
        ? 1 + Math.floor(random() * 27)
        : 28 + Math.floor(random() * 54);
    const level = 2 + Math.floor(random() * 13);
    const hand = cards.slice(0, size);
    let previous = null;
    if (random() < 0.6) {
      const rest = cards.slice(size, size + 27);
      const options = slow.moves(rest, level);
      previous = options[Math.floor(random() * options.length)] ?? null;
    }
    const exact = random() < 0.1;
    found += compareMoves(hand, level, previous, exact, `random ${i}`);
    bySize[
      size <= 5 ? "1-5" : size <= 15 ? "6-15" : size <= 27 ? "16-27" : "28-81"
    ]++;
  }
  return { positions: POSITIONS, movesListed: found, bySize };
}

// ---------- 2 and 3. whole matches ----------
function playMatch(engine, seed, levels, checkPositions) {
  const g = new engine.Game({ random: seeded(seed) });
  const aiRandom = seeded(seed ^ 0x9e3779b9);
  const trace = [];
  let positions = 0;
  for (let deal = 0; deal < 30 && g.phase !== "game-over"; deal++) {
    g.deal();
    while (g.phase === "tribute") {
      // Seat 0's return is left to the player; return its lowest allowed card.
      const r = g.returns[0];
      const back = engine.sorted(
        engine.returnableCards(g.hands[r.from], r.received),
        g.level,
      )[0];
      g.returnTribute(back.id, r.from);
    }
    let steps = 0;
    while (g.phase === "playing" && steps++ < 3000) {
      const p = g.turn;
      if (checkPositions) {
        compareMoves(g.hands[p], g.level, g.trick?.move ?? null, false, `match ${seed} hand`);
        compareMoves(unseenCards(g, p), g.level, g.trick?.move ?? null, false, `match ${seed} unseen`);
        positions += 2;
      }
      const m = engine.chooseAI(g, p, levels[p % 2], aiRandom);
      if (m) {
        g.play(p, m.cards.map((c) => c.id), m.key);
        trace.push(`${p}:${m.key}:${m.cards.map((c) => c.id).join(",")}:${m.as.map((c) => c.r + c.s).join(",")}`);
      } else {
        g.pass(p);
        trace.push(`${p}:pass`);
      }
    }
    if (!["round-over", "game-over"].includes(g.phase))
      throw Error(`deal did not finish: seed ${seed}`);
    trace.push(JSON.stringify(g.result));
  }
  return {
    trace,
    history: g.history,
    scorebook: g.scorebook,
    levels: g.levels,
    phase: g.phase,
    positions,
  };
}

function wholeMatches() {
  const hash = { slow: createHash("sha256"), fast: createHash("sha256") };
  let matches = 0,
    deals = 0,
    plays = 0,
    positions = 0,
    gamesWon = 0;
  const ms = { slow: 0, fast: 0 };
  for (const a of LEVELS)
    for (const b of LEVELS)
      for (let i = 0; i < MATCHES; i++) {
        const seed = SEED * 1_000_003 + matches;
        let t = performance.now();
        const s = playMatch(slow, seed, [a, b], false);
        ms.slow += performance.now() - t;
        t = performance.now();
        const f = playMatch(fast, seed, [a, b], false);
        ms.fast += performance.now() - t;
        // Real positions, checked in a separate replay so timing stays fair.
        positions += playMatch(slow, seed, [a, b], true).positions;
        const { positions: _s, ...sameS } = s,
          { positions: _f, ...sameF } = f;
        if (!isDeepStrictEqual(sameS, sameF))
          note({ where: `match ${seed}`, pairing: `${a} vs ${b}` });
        hash.slow.update(JSON.stringify(sameS));
        hash.fast.update(JSON.stringify(sameF));
        matches++;
        deals += s.trace.filter((x) => x.startsWith("{")).length;
        plays += s.trace.filter((x) => !x.startsWith("{")).length;
        gamesWon += s.phase === "game-over";
      }
  return {
    pairings: LEVELS.length ** 2,
    matchesPerPairing: MATCHES,
    matches,
    deals,
    turns: plays,
    gamesFinished: gamesWon,
    realPositions: positions,
    slowSeconds: +(ms.slow / 1000).toFixed(1),
    fastSeconds: +(ms.fast / 1000).toFixed(1),
    speedup: +(ms.slow / ms.fast).toFixed(2),
    traceHash: { slow: hash.slow.digest("hex"), fast: hash.fast.digest("hex") },
  };
}

const started = new Date();
const t0 = performance.now();
const random = randomPositions();
const randomTiming = { ...timing };
const matches = wholeMatches();
const commit = (() => {
  try {
    return execSync("git rev-parse HEAD", { encoding: "utf8" }).trim();
  } catch {
    return null;
  }
})();
const report = {
  started: started.toISOString(),
  seconds: +((performance.now() - t0) / 1000).toFixed(1),
  commit,
  node: process.version,
  seed: SEED,
  random: {
    ...random,
    slowSeconds: +(randomTiming.slowMs / 1000).toFixed(1),
    fastSeconds: +(randomTiming.fastMs / 1000).toFixed(1),
    speedup: +(randomTiming.slowMs / randomTiming.fastMs).toFixed(2),
  },
  matches,
  disagreements: problems.length,
  problems,
};
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify(report, null, 2));
if (problems.length) process.exit(1);
