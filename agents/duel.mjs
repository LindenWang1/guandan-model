// Single hands of one agent against another, DanZero included, for choosing
// settings: every deal is played from both sides at a random level, without
// tribute, and the agents' net levels per hand are compared deal by deal.
//
//   node agents/duel.mjs <A> <B> --first 796001 --deals 200 [--jobs 4] --out results.jsonl
//
// A and B are agents of agents/tournament.mjs or "danzero" (its published
// network, from the benchmark cache). Every finished deal is one line of the
// output and is kept, so a stopped run carries on when started again. Deals
// decide from their own seed, so the order and the number of jobs change
// nothing.

import { spawn } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { Game, chooseAI } from "../fast/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { recordPlay } from "./danzero.mjs";
import { makeDanZeroAgent, startDzServer } from "./dzsearch.mjs";
import { levelFor, makeAgent } from "./tournament.mjs";

const MODEL = ".cache/benchmark/Danzero_plus/wintest/danzero/q_network.ckpt";
let server;
const agent = (spec, deal) => {
  if (spec !== "danzero") return makeAgent(spec, deal);
  server ??= startDzServer({ model: MODEL });
  return makeDanZeroAgent(server, seeded(deal)).play;
};

export function duel(deal, a, b) {
  const level = levelFor(deal, "random"),
    nets = [];
  let ms = 0;
  for (const swap of [false, true]) {
    const agents = swap ? [agent(b, deal), agent(a, deal)] : [agent(a, deal), agent(b, deal)];
    const random = seeded(deal ^ 0x9e3779b9); // only the Easy level draws from it
    const g = new Game({ random: seeded(deal), manualTribute: true });
    g.levels = [level, level];
    g.deal();
    g.dzEvents = [];
    while (g.phase === "playing") {
      const p = g.turn,
        ai = agents[p % 2],
        t = performance.now(),
        m = typeof ai === "function" ? ai(g, p) : chooseAI(g, p, ai, random);
      if ((p % 2 === 1) === swap) ms += performance.now() - t;
      recordPlay(g, p, m);
    }
    const mine = swap ? 1 : 0;
    nets.push((g.result.winner === mine ? 1 : -1) * g.result.delta);
  }
  return { deal, nets, ms: Math.round(ms) };
}

function finished(out) {
  const rows = new Map();
  if (existsSync(out))
    for (const l of readFileSync(out, "utf8").split("\n"))
      try {
        const r = JSON.parse(l);
        rows.set(r.deal, r);
      } catch {}
  return rows;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const { values: o, positionals: [a, b] } = parseArgs({
    allowPositionals: true,
    options: {
      first: { type: "string" }, deals: { type: "string" }, jobs: { type: "string", default: "4" },
      out: { type: "string" }, part: { type: "string" },
    },
  });
  const first = Number(o.first), n = Number(o.deals), jobs = Number(o.jobs);
  mkdirSync(dirname(o.out), { recursive: true });
  // A line cut off by a stop gets its end, so the next deal starts afresh.
  if (o.part === undefined && existsSync(o.out) && !/(^|\n)$/.test(readFileSync(o.out, "utf8"))) appendFileSync(o.out, "\n");
  if (o.part !== undefined) {
    const done = finished(o.out);
    for (let d = first + Number(o.part); d < first + n; d += jobs)
      if (!done.has(d)) appendFileSync(o.out, JSON.stringify(duel(d, a, b)) + "\n");
    server?.close();
    process.exit(0);
  }
  const self = fileURLToPath(import.meta.url);
  const codes = await Promise.all(
    Array.from({ length: jobs }, (_, i) => new Promise((ok) =>
      spawn(process.execPath, [self, a, b, "--first", o.first, "--deals", o.deals, "--jobs", o.jobs, "--out", o.out, "--part", String(i)], { stdio: "inherit" }).on("exit", ok))),
  );
  if (codes.some((c) => c !== 0)) process.exit(1);
  const rows = [...finished(o.out).values()].filter((r) => r.deal >= first && r.deal < first + n);
  const x = rows.map((r) => (r.nets[0] + r.nets[1]) / 2), mean = x.reduce((s, v) => s + v, 0) / x.length;
  const se = Math.sqrt(x.reduce((s, v) => s + (v - mean) ** 2, 0) / (x.length - 1) / x.length);
  const ms = rows.reduce((s, r) => s + r.ms, 0) / rows.length / 2;
  console.log(`${a} vs ${b}: ${mean.toFixed(3)} levels per hand, standard error ${se.toFixed(3)}, ${rows.length} deals, ${(ms / 1000).toFixed(2)} s of A per hand`);
}
