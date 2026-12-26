// Tunes the numbers in Expert's scoring by evolution (separable CMA-ES), over
// single hands played by the compiled Expert (agents/kernel/rollout.c).
//
//   node agents/tune_expert.mjs --out results/tuning/expert-weights --generations 200 [--jobs 4]
//        [--from weights.json] [--pop 24] [--deals 160] [--seed 1] [--minutes 100] [--every 20]
//
// The numbers are Expert's own (DEFAULT_WEIGHTS) and the extra terms of the
// compiled version (EXTRA_WEIGHTS). Each generation draws `pop` sets around
// the current mean and plays them all on the same fresh deals, `deals` at each
// of the 13 levels from both sides, against Expert and against the means of up
// to two earlier generations (one is added every `every`), so a set cannot win
// by beating one opponent only. The state is saved after every generation and
// a started-again run carries on. No agent of anyone else's takes part.

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync, appendFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { DEFAULT_WEIGHTS } from "../fast/dist/expert-ai.js";
import { seeded } from "../game/ai/arena.mjs";
import { loadRollout } from "./kernel/rollout.mjs";

// Where the search starts and the size of one step, for each number. Expert's
// own start at their values and move by about a third of them.
const START = {
  ...Object.fromEntries(Object.entries(DEFAULT_WEIGHTS).map(([k, v]) => [k, [v, Math.max(0.2, v * 0.35)]])),
  lowSingle: [0, 1], dangerAt: [6, 2], leadBossEarly: [0, 3], passLast: [0, 4], passCards: [0, 0.2], passPartner: [0, 4],
  followHigh: [0, 3], followBombRest: [0, 0.5], overPartner: [12, 5], overPartnerHeight: [0.5, 0.5], overPartnerBomb: [25, 6],
  lowPair: [0, 1], lowTriple: [0, 1], bombSize: [0, 1], ctrlLevel: [0, 1], ctrlSmall: [0, 1], ctrlBig: [0, 1.5],
  runStraight: [0, 1.5], runTube: [0, 1.5], runPlate: [0, 1.5],
  leadSingle: [0, 1.5], leadPair: [0, 1.5], leadTriple: [0, 1.5], leadFull: [0, 1.5], leadStraight: [0, 1.5], leadTube: [0, 1.5], leadPlate: [0, 1.5],
  leadHeightLate: [0, 0.2], followHeightLate: [0, 0.15], bombLength: [0, 1.5], bombHeight: [0, 0.2], bombTrick: [0, 0.3], bombPlan: [0, 0.1],
  passHeight: [0, 0.3], passNear: [0, 1], passPartnerNear: [0, 0.5],
  ctrlTop: [0, 2], leadLast: [0, 4], leadLastBoss: [0, 6], leadTwoBoss: [0, 4], followLast: [0, 4], followLastBoss: [0, 6], followTwoBoss: [0, 4],
  passLastPlay: [0, 5], leadNear: [0, 0.3], followNear: [0, 0.3],
};
const NAMES = Object.keys(START);
export const weightsOf = (x) => Object.fromEntries(NAMES.map((k, i) => [k, START[k][0] + START[k][1] * x[i]]));

if (process.argv.includes("--worker")) {
  const k = loadRollout();
  for await (const line of createInterface({ input: process.stdin })) {
    const { id, x, rivals, seed, deals, level } = JSON.parse(line);
    const nets = rivals.map((r) => {
      k.setWeights(weightsOf(x), r ? weightsOf(r) : {});
      return k.arena(level, seed, deals).sum / (2 * deals);
    });
    process.stdout.write(JSON.stringify({ id, nets }) + "\n");
  }
  process.exit(0);
}

const { values: o } = parseArgs({
  options: {
    out: { type: "string" }, from: { type: "string" }, generations: { type: "string", default: "200" }, jobs: { type: "string", default: "4" },
    pop: { type: "string", default: "24" }, deals: { type: "string", default: "160" }, every: { type: "string", default: "20" },
    minutes: { type: "string", default: "100" }, sigma: { type: "string", default: "0.4" }, seed: { type: "string", default: "1" },
  },
});
const started = Date.now();
mkdirSync(o.out, { recursive: true });
const file = `${o.out}/state.json`;
const D = NAMES.length, lambda = Number(o.pop), mu = lambda >> 1, nDeals = Number(o.deals);
let ws = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
const total = ws.reduce((a, b) => a + b);
ws = ws.map((w) => w / total);
const mueff = 1 / ws.reduce((a, w) => a + w * w, 0);
const cs = (mueff + 2) / (D + mueff + 5), ds = 1 + cs + 2 * Math.max(0, Math.sqrt((mueff - 1) / (D + 1)) - 1);
const cc = (4 + mueff / D) / (D + 4 + (2 * mueff) / D);
// The separable update (only variances), which learns faster in few generations.
const sep = (D + 2) / 3;
const c1 = Math.min(0.5, (sep * 2) / ((D + 1.3) ** 2 + mueff)), cmu = Math.min(1 - c1, (sep * 2 * (mueff - 2 + 1 / mueff)) / ((D + 2) ** 2 + mueff));
const chiN = Math.sqrt(D) * (1 - 1 / (4 * D) + 1 / (21 * D * D));
const from = o.from && JSON.parse(readFileSync(o.from, "utf8"));
const s = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : {
  gen: 0, mean: o.from ? NAMES.map((k, i) => ((from[k] ?? START[k][0]) - START[k][0]) / START[k][1]) : Array(D).fill(0), sigma: Number(o.sigma), C: Array(D).fill(1), ps: Array(D).fill(0), pc: Array(D).fill(0), rivals: [],
};
const self = fileURLToPath(import.meta.url);
const workers = Array.from({ length: Number(o.jobs) }, () => {
  const child = spawn(process.execPath, [self, "--worker"], { stdio: ["pipe", "pipe", "inherit"] });
  const w = { child, wait: null };
  createInterface({ input: child.stdout }).on("line", (l) => w.wait(JSON.parse(l)));
  return w;
});
const ask = (w, job) => new Promise((ok) => ((w.wait = ok), w.child.stdin.write(JSON.stringify(job) + "\n")));

while (s.gen < Number(o.generations) && (Date.now() - started) / 60000 < Number(o.minutes)) {
  const random = seeded(Number(o.seed) * 7919 + s.gen);
  const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  const dealSeed = Math.floor(random() * 2 ** 31), rivals = [null, ...s.rivals.slice(-2)];
  const zs = Array.from({ length: lambda }, () => Array.from({ length: D }, normal));
  const xs = zs.map((z) => z.map((v, i) => s.mean[i] + s.sigma * Math.sqrt(s.C[i]) * v));
  const jobs = [], sums = xs.map(() => rivals.map(() => 0));
  for (let level = 2; level <= 14; level++) xs.forEach((x, id) => jobs.push({ id, x, rivals, seed: dealSeed + level, deals: nDeals, level }));
  await Promise.all(workers.map(async (w) => {
    while (jobs.length) {
      const r = await ask(w, jobs.shift());
      r.nets.forEach((v, i) => (sums[r.id][i] += v / 13));
    }
  }));
  const score = sums.map((r) => r.reduce((a, b) => a + b, 0) / r.length);
  const order = score.map((_, i) => i).sort((a, b) => score[b] - score[a]).slice(0, mu);
  const step = Array(D).fill(0);
  order.forEach((k, r) => zs[k].forEach((v, i) => (step[i] += ws[r] * v)));
  s.mean = s.mean.map((m, i) => m + s.sigma * Math.sqrt(s.C[i]) * step[i]);
  s.ps = s.ps.map((p, i) => (1 - cs) * p + Math.sqrt(cs * (2 - cs) * mueff) * step[i]);
  const norm = Math.sqrt(s.ps.reduce((a, v) => a + v * v, 0));
  const h = norm / Math.sqrt(1 - (1 - cs) ** (2 * (s.gen + 1))) < (1.4 + 2 / (D + 1)) * chiN ? 1 : 0;
  s.pc = s.pc.map((p, i) => (1 - cc) * p + h * Math.sqrt(cc * (2 - cc) * mueff) * Math.sqrt(s.C[i]) * step[i]);
  s.C = s.C.map((c, i) => (1 - c1 - cmu) * c + c1 * (s.pc[i] ** 2 + (1 - h) * cc * (2 - cc) * c) +
    cmu * order.reduce((a, k, r) => a + ws[r] * c * zs[k][i] ** 2, 0));
  s.sigma *= Math.exp((cs / ds) * (norm / chiN - 1));
  s.gen++;
  const line = { gen: s.gen, nets: rivals.map((_, i) => sums.reduce((a, r) => a + r[i], 0) / lambda), best: Math.max(...score), sigma: s.sigma, minutes: (Date.now() - started) / 60000 };
  if (s.gen % Number(o.every) === 0) s.rivals.push(s.mean);
  appendFileSync(`${o.out}/log.jsonl`, JSON.stringify(line) + "\n");
  writeFileSync(file, JSON.stringify(s));
  writeFileSync(`${o.out}/weights.json`, JSON.stringify(weightsOf(s.mean), null, 1) + "\n");
  console.log(JSON.stringify(line));
}
workers.forEach((w) => w.child.stdin.end());
