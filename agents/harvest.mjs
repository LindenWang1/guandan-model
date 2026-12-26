// Training positions for the small network over the tuned Expert (rollout.c, Net).
//
//   node agents/harvest.mjs --out runs/refiner/r1 --weights models/deep/weights.json [--net net.json]
//        --hands 200000 [--seed 1] [--rate 0.4] [--jobs 4]
//
// Self-play hands of the compiled agent, spread evenly over the 13 levels; at a
// share of the choices every alternative is played out from the real position
// (harvest() in rollout.c, which describes the records). Writes one file per
// job. Everything follows from --seed.

import { spawn } from "node:child_process";
import { closeSync, mkdirSync, openSync, readFileSync, writeSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { loadRollout } from "./kernel/rollout.mjs";

const { values: o } = parseArgs({
  options: {
    out: { type: "string" }, weights: { type: "string" }, net: { type: "string" }, hands: { type: "string" },
    seed: { type: "string", default: "1" }, rate: { type: "string", default: "0.4" }, jobs: { type: "string", default: "4" }, part: { type: "string" },
  },
});
const BLOCK = 100; // hands per call, which fit the C code's buffer
if (o.part === undefined) {
  mkdirSync(o.out, { recursive: true });
  const codes = await Promise.all(Array.from({ length: Number(o.jobs) }, (_, i) => new Promise((ok) =>
    spawn(process.execPath, [fileURLToPath(import.meta.url), ...process.argv.slice(2), "--part", String(i)], { stdio: "inherit" }).on("exit", ok))));
  process.exit(codes.some(Boolean) ? 1 : 0);
}
const k = loadRollout();
k.setWeights(JSON.parse(readFileSync(o.weights, "utf8")));
if (o.net) k.setNets(JSON.parse(readFileSync(o.net, "utf8")).net);
const part = Number(o.part), file = openSync(`${o.out}/part${part}.bin`, "w");
let bytes = 0;
for (let b = part; b * BLOCK < Number(o.hands); b += Number(o.jobs)) {
  const data = k.harvest(2 + (b % 13), Number(o.seed) * 1000003 + b, BLOCK, Number(o.rate));
  if (data.length > (1 << 22) - 1500) throw Error("The buffer is full: lower --rate");
  writeSync(file, data);
  bytes += data.length;
}
closeSync(file);
console.log(JSON.stringify({ part, bytes }));
