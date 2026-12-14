// Plays the matches of a benchmark config with every choice recorded
// (benchmark/trace.py), for studying games move by move (ml/loss_study.py).
//
//   node benchmark/trace.mjs --config benchmark/step6-network.json --only "bot:ai2" \
//     [--first 1000] [--part 0 --parts 1] --out trace.jsonl
//
// The matches are those benchmark/run.mjs would play for the same config and
// --only (same ids, seeds and seats, so the same results), in the same order;
// --first keeps the first N, and --part/--parts keeps every parts-th match
// from part, to split a trace over processes. One process plays them one
// after another.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { parseArgs } from "node:util";
import { matchList, pairingName } from "./run.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const { values } = parseArgs({
  options: {
    config: { type: "string" },
    only: { type: "string" },
    first: { type: "string" },
    part: { type: "string", default: "0" },
    parts: { type: "string", default: "1" },
    out: { type: "string" },
    cache: { type: "string", default: join(HERE, "..", ".cache", "benchmark") },
  },
});
if (!values.config || !values.out) throw Error("Give --config and --out.");
const config = JSON.parse(readFileSync(values.config, "utf8"));
if (values.only) config.pairings = config.pairings.filter((p) => pairingName(p).includes(values.only));
if (!config.pairings.length) throw Error("No pairing matches --only.");
const bots = JSON.parse(readFileSync(join(HERE, "bots.json"), "utf8"));
let matches = matchList(config, { cache: values.cache, bots });
if (values.first) matches = matches.slice(0, Number(values.first));
matches = matches.filter((_, i) => i % Number(values.parts) === Number(values.part));
const temp = mkdtempSync(join(tmpdir(), "guandan-trace-"));
try {
  const job = join(temp, "job.json");
  writeFileSync(
    job,
    JSON.stringify({
      ogd: join(values.cache, "OpenGuanDan", "guandan-java"),
      maxHands: config.maxHands ?? 500,
      timeout: config.timeout ?? 900,
      matches: matches.map((m) => ({ id: m.id, seed: m.seed, seats: m.seats })),
    }),
  );
  const r = spawnSync("python3", ["-I", join(HERE, "trace.py"), job, values.out], {
    stdio: "inherit",
    env: { ...process.env, PYTHONHASHSEED: "0" },
  });
  if (r.status !== 0) throw Error(`trace.py exited with ${r.status}`);
} finally {
  rmSync(temp, { recursive: true, force: true });
}
