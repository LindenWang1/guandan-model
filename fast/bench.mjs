// Measures how much faster fast/dist is than game/dist.
//
//   node fast/bench.mjs [--reps 3] [--old <checkout>] [--out results/fast/bench.json]
//
// 1. moves() alone on 50,000 fixed random positions.
// 2. Whole hands with the built-in Expert and Hard AIs at all four seats.
// 3. With --old (a checkout whose agents still import game/dist, such as a
//    `git worktree` of the commit before the switch): the same tournament
//    command run in both checkouts, timed, with the per-deal rows compared.
//
// Each measurement alternates the two engines and keeps the median of
// --reps runs, so a busy moment on the machine does not favour either side.
// Run it on an otherwise idle machine.

import { writeFileSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { cpus } from "node:os";
import { isDeepStrictEqual } from "node:util";
import * as slow from "../game/dist/engine.js";
import * as fast from "./dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
};
const REPS = Number(opt("reps", 3));
const OLD = opt("old", null);
const OUT = opt("out", "results/fast/bench.json");
const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

function compare(name, unit, count, run) {
  const times = { slow: [], fast: [] };
  for (let r = 0; r < REPS; r++)
    for (const side of r % 2 ? ["fast", "slow"] : ["slow", "fast"]) {
      const t = performance.now();
      run(side === "slow" ? slow : fast);
      times[side].push(performance.now() - t);
    }
  const s = median(times.slow), f = median(times.fast);
  const row = {
    name,
    unit,
    count,
    slowMs: +(s / count).toFixed(3),
    fastMs: +(f / count).toFixed(3),
    speedup: +(s / f).toFixed(2),
  };
  console.log(`${name}: ${row.slowMs} -> ${row.fastMs} ms per ${unit} (${row.speedup}x)`);
  return row;
}

// 1. moves() alone.
const random = seeded(7);
const positions = Array.from({ length: 50_000 }, () => {
  const cards = slow.shuffled(random);
  const size = random() < 0.8 ? 1 + Math.floor(random() * 27) : 28 + Math.floor(random() * 54);
  const level = 2 + Math.floor(random() * 13);
  const options = slow.moves(cards.slice(size, size + 27), level);
  const previous = random() < 0.6 ? (options[Math.floor(random() * options.length)] ?? null) : null;
  return [cards.slice(0, size), level, previous];
});
const rows = [
  compare("moves()", "call", positions.length, (e) => {
    for (const [hand, level, previous] of positions) e.moves(hand, level, previous);
  }),
];

// 2. Whole hands.
const playHands = (e, level, n) => {
  for (let seed = 1; seed <= n; seed++) {
    const g = new e.Game({ random: seeded(seed), manualTribute: true });
    g.deal();
    const ai = seeded(seed ^ 0x9e3779b9);
    while (g.phase === "playing") {
      const m = e.chooseAI(g, g.turn, level, ai);
      if (m) g.play(g.turn, m.cards.map((c) => c.id), m.key);
      else g.pass(g.turn);
    }
  }
};
rows.push(compare("Expert AI, 4 seats", "hand", 100, (e) => playHands(e, "expert", 100)));
rows.push(compare("Hard AI, 4 seats", "hand", 400, (e) => playHands(e, "hard", 400)));

// 3. Agents, through the tournament script in each checkout.
const agents = [];
if (OLD) {
  const runs = [
    ["search:rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12", "expert", 4],
    ["neural-pass:models/selfplay-phase6.json", "expert", 100],
  ];
  for (const [a, b, deals] of runs) {
    const times = { slow: [], fast: [] }, out = {};
    for (let r = 0; r < REPS; r++)
      for (const side of r % 2 ? ["fast", "slow"] : ["slow", "fast"]) {
        const cwd = side === "slow" ? resolve(OLD) : process.cwd();
        const file = resolve(`/tmp/fast-bench-${side}.json`);
        const t = performance.now();
        execFileSync("node", ["agents/tournament.mjs", a, b, "--deals", String(deals), "--first", "10001", "--workers", "1", "--out", file], { cwd, stdio: "ignore" });
        times[side].push(performance.now() - t);
        out[side] = JSON.parse(readFileSync(file, "utf8")).rows;
      }
    const s = median(times.slow), f = median(times.fast);
    const row = {
      name: `${a} vs ${b}`,
      unit: "deal (2 hands)",
      count: deals,
      slowMs: +(s / deals).toFixed(1),
      fastMs: +(f / deals).toFixed(1),
      speedup: +(s / f).toFixed(2),
      sameRows: isDeepStrictEqual(out.slow, out.fast),
    };
    console.log(`${row.name}: ${row.slowMs} -> ${row.fastMs} ms per deal (${row.speedup}x), same rows: ${row.sameRows}`);
    agents.push(row);
  }
}

const report = {
  date: new Date().toISOString(),
  node: process.version,
  cpu: cpus()[0]?.model ?? null,
  reps: REPS,
  engine: rows,
  agents,
};
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, JSON.stringify(report, null, 2) + "\n");
