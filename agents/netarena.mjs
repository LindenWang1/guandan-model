// Two small networks over the tuned Expert (rollout.c, Net) against each other
// in the compiled engine, which plays about 4,000 hands a second.
//
//   node agents/netarena.mjs <A.json|none> <B.json|none> [--deals 19500] [--seed 77]
//        [--weights models/deep/weights.json]
//
// Every deal is played from both sides, evenly over the 13 levels, without
// tribute. Prints A's net levels per hand with the standard error over deals.

import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { loadRollout } from "./kernel/rollout.mjs";

const { values: o, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    deals: { type: "string", default: "19500" }, seed: { type: "string", default: "77" },
    weights: { type: "string", default: "models/deep/weights.json" },
  },
});
const read = (f) => JSON.parse(readFileSync(f, "utf8")),
  [a, b] = positionals.map((f) => (f === "none" ? null : read(f).net)),
  k = loadRollout(),
  per = Math.ceil(Number(o.deals) / 13),
  deals = 13 * per;
k.setWeights(read(o.weights));
k.setNets(a, b);
let sum = 0, squares = 0;
for (let level = 2; level <= 14; level++) {
  const r = k.arena(level, Number(o.seed) * 1000 + level, per);
  sum += r.sum;
  squares += r.squares;
}
const mean = sum / deals;
console.log(JSON.stringify({
  a: positionals[0], b: positionals[1], deals, levelsPerHand: mean / 2,
  se: Math.sqrt((squares / deals - mean ** 2) / deals) / 2,
}));
