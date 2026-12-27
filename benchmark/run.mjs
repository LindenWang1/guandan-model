// Runs the OpenGuanDan benchmark from one command and writes the results
// with 95% confidence intervals.
//
//   sh benchmark/fetch.sh                  # once: OpenGuanDan and the bots
//   node benchmark/run.mjs [--config benchmark/baseline.json]
//       [--cache .cache/benchmark] [--jobs 4] [--out results/benchmark/baseline.json]
//       [--only <text>] [--resume]
//
// A config lists pairings: one of our agents (any spec agents/tournament.mjs
// accepts) against an opponent, "bot:<name>" for a competition bot in
// benchmark/bots.json or "agent:<spec>" for another of our agents. Each
// pairing plays `seeds` deals twice, once from each side: the table seed is
// the same, so the two teams swap cards and seats. The same table seeds are
// used for every pairing, so agents are compared on the same deals.
// An agent against itself (a mirror) plays each deal once, from side A, and
// checks that seats 0 and 2 have no edge. --only keeps the pairings whose
// name contains the text.
//
// Matches run in OpenGuanDan's own simulator (benchmark/driver.py), spread
// over --jobs processes. Every match is fully determined by its seeds, so a
// rerun gives the same results.

import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { cpus, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { spawn, execFileSync } from "node:child_process";
import { parseArgs } from "node:util";
import { fileURLToPath, pathToFileURL } from "node:url";
import { wilson } from "./stats.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, "..");

export const pairingName = (p) => `${p.agent} vs ${p.opponent}`;

// One competition bot's seat: its client file `i` (0 or 1) at seat k. A bot
// lives in guandan_mcc unless bots.json names another repository; a bot
// with a `model` is DanZero's network, whose weights the host loads.
function botSeat(name, k, i, matchSeed, { cache, bots }) {
  const bot = bots[name];
  if (!bot || name.startsWith("_")) throw Error(`No bot ${name}`);
  const repo = join(cache, bot.repo ?? "guandan_mcc");
  const dir = join(repo, bot.dir);
  return {
    cmd: [
      "python3", "-I", join(HERE, "bothost.py"),
      "--dir", dir, "--client", bot.clients[i],
      "--name", `client${k}`, "--seed", String(matchSeed * 4 + k),
      ...(bot.model ? ["--model", join(repo, bot.model)] : []),
    ],
    copy: (bot.copy ?? []).map((f) => join(dir, f)),
  };
}

// The four seats of one match. Our agent sits at seats 0 and 2 on side A
// and at seats 1 and 3 on side B. "Our agent" may also be a bot
// ("bot:<name>"), to test a published agent against the others.
export function seatsFor(pairing, side, matchSeed, env) {
  const seat = (spec, k, i) => {
    if (spec.startsWith("bot:")) return botSeat(spec.slice(4), k, i, matchSeed, env);
    return { cmd: ["node", join(HERE, "seat.mjs"), "--agent", spec, "--seed", String(matchSeed * 4 + k)] };
  };
  const opponent = pairing.opponent;
  if (!opponent.startsWith("agent:") && !opponent.startsWith("bot:")) throw Error(`Unknown opponent ${opponent}`);
  const seats = [];
  const ourSeats = side === "A" ? [0, 2] : [1, 3];
  let i = 0;
  let j = 0;
  for (let k = 0; k < 4; k++)
    seats.push(
      ourSeats.includes(k)
        ? seat(pairing.agent, k, j++)
        : seat(opponent.startsWith("agent:") ? opponent.slice(6) : opponent, k, i++),
    );
  return seats;
}

// An agent against itself would play the same match from both sides, so a
// mirror pairing plays side A only.
const isMirror = (p) => p.opponent === (p.agent.startsWith("bot:") ? p.agent : `agent:${p.agent}`);

export function matchList(config, env) {
  const list = [];
  for (const p of config.pairings) {
    for (let s = 1; s <= p.seeds; s++) {
      const seed = config.seed + s;
      for (const side of isMirror(p) ? ["A"] : ["A", "B"])
        list.push({
          id: `${pairingName(p)} | seed ${seed} | side ${side}`,
          pairing: pairingName(p),
          seed,
          side,
          seats: seatsFor(p, side, seed, env),
        });
    }
  }
  return list;
}

// Seat failures that a busy machine or a stop can cause.
const INTERRUPTED = /gave no answer|exited|closed its input/;

// The results already saved in a --resume file: one JSON line per finished
// match, as the driver gave it. Only lines for matches still in the list
// count, a match saved twice counts once, and a last line cut off by a stop
// is ignored, so that match is played again.
export function savedResults(file, matches) {
  if (!existsSync(file)) return [];
  const wanted = new Set(matches.map((m) => m.id));
  const byId = new Map();
  for (const line of readFileSync(file, "utf8").split("\n")) {
    if (!line.trim()) continue;
    let r;
    try {
      r = JSON.parse(line);
    } catch {
      continue;
    }
    // A match whose seat stopped answering is played again; if the bot itself
    // crashed, it crashes again.
    if (r && wanted.has(r.id) && !byId.has(r.id) && !INTERRUPTED.test(r.error ?? "")) byId.set(r.id, r);
  }
  return [...byId.values()];
}

const lineId = (line) => {
  try {
    return JSON.parse(line).id;
  } catch {
    return undefined;
  }
};

function runJob(job, file, save) {
  writeFileSync(file, JSON.stringify(job));
  return new Promise((done, fail) => {
    const child = spawn("python3", ["-I", join(HERE, "driver.py"), file], {
      env: { ...process.env, PYTHONHASHSEED: "0" },
      stdio: ["ignore", "pipe", "inherit"],
    });
    const results = [];
    let buffer = "";
    child.stdout.on("data", (d) => {
      buffer += d;
      let n;
      while ((n = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, n);
        buffer = buffer.slice(n + 1);
        if (!line.trim()) continue;
        const r = JSON.parse(line);
        results.push(r);
        save?.(r);
        process.stderr.write(`${r.error ? "ERROR " : ""}${r.id}${r.error ? `: ${r.error}` : ""}\n`);
      }
    });
    child.on("exit", (code) =>
      code === 0 ? done(results) : fail(Error(`driver exited with ${code}`)),
    );
  });
}

// Sums one of our seats' SEATSTATS into a running total.
function addStats(total, s) {
  for (const [k, v] of Object.entries(s)) {
    // A largest value (maxMs) is the largest over seats, not their sum.
    if (typeof v === "number") total[k] = k.startsWith("max") ? Math.max(total[k] ?? 0, v) : (total[k] ?? 0) + v;
    else if (v && typeof v === "object") addStats((total[k] ??= {}), v);
  }
}

export function summarise(config, matches, results) {
  const byId = new Map(results.map((r) => [r.id, r]));
  return config.pairings.map((p) => {
    const name = pairingName(p);
    const mine = matches.filter((m) => m.pairing === name).map((m) => ({ m, r: byId.get(m.id) }));
    const errors = mine.filter(({ r }) => !r || r.error);
    const played = mine.filter(({ r }) => r && !r.error);
    const won = played.filter(({ m, r }) => r.winner === (m.side === "A" ? 0 : 1));
    const bySeed = {};
    for (const { m, r } of played)
      (bySeed[m.seed] ??= []).push(r.winner === (m.side === "A" ? 0 : 1));
    const pairs = { both: 0, split: 0, neither: 0 };
    for (const w of Object.values(bySeed))
      if (w.length === 2) pairs[w[0] && w[1] ? "both" : w[0] || w[1] ? "split" : "neither"]++;
    const ourStats = {};
    for (const { m, r } of played)
      for (const k of m.side === "A" ? [0, 2] : [1, 3]) if (r.seats?.[k]) addStats(ourStats, r.seats[k]);
    delete ourStats.agent;
    const ci = wilson(won.length, played.length);
    // With the same agent on all four seats, the win rate measures whether
    // seats 0 and 2 have an edge.
    let seatCheck;
    if (isMirror(p)) {
      const sideA = played.filter(({ m }) => m.side === "A");
      const team0 = sideA.filter(({ r }) => r.winner === 0).length;
      const c = wilson(team0, sideA.length);
      seatCheck = { matches: sideA.length, team0Wins: team0, rate: c.rate, ci95: [c.low, c.high] };
    }
    return {
      pairing: name,
      agent: p.agent,
      opponent: p.opponent,
      seeds: p.seeds,
      matches: played.length,
      wins: won.length,
      winRate: ci.rate,
      ci95: [ci.low, ci.high],
      seedPairs: pairs,
      errors: errors.map(({ m, r }) => ({ id: m.id, error: r?.error ?? "no result" })),
      meanHands: played.reduce((a, { r }) => a + r.hands.length, 0) / (played.length || 1),
      resets: played.reduce((a, { r }) => a + r.resets, 0),
      seconds: Math.round(played.reduce((a, { r }) => a + r.seconds.reduce((x, y) => x + y, 0), 0) * 10) / 10,
      ourSeats: ourStats,
      ...(seatCheck && { seatCheck }),
    };
  });
}

const pct = (x) => (x == null ? "-" : `${(100 * x).toFixed(1)}%`);

export function table(summary) {
  const rows = [
    "| Our agent | Opponent | Matches | Our wins | Win rate | 95% interval | Errors |",
    "|---|---|---:|---:|---:|---|---:|",
  ];
  for (const s of summary)
    rows.push(
      `| ${s.agent} | ${s.opponent} | ${s.matches} | ${s.wins} | ${pct(s.winRate)} | ${pct(s.ci95[0])} to ${pct(s.ci95[1])} | ${s.errors.length} |`,
    );
  const checks = summary.filter((s) => s.seatCheck);
  if (checks.length) rows.push("", "Seat check (an agent against itself; seats 0 and 2 should win about half):", "");
  for (const s of checks) {
    const c = s.seatCheck;
    rows.push(`- ${s.agent}: seats 0 and 2 won ${c.team0Wins} of ${c.matches} (${pct(c.rate)}, 95% interval ${pct(c.ci95[0])} to ${pct(c.ci95[1])})`);
  }
  return rows.join("\n") + "\n";
}

function commitOf(dir) {
  try {
    return execFileSync("git", ["-C", dir, "rev-parse", "HEAD"]).toString().trim();
  } catch {
    return null;
  }
}

// Tracked files that differ from the commit, so a result says when the code
// that ran was not the code committed.
function uncommitted(dir) {
  try {
    return execFileSync("git", ["-C", dir, "status", "--porcelain", "--untracked-files=no"])
      .toString()
      .split("\n")
      .filter(Boolean);
  } catch {
    return null;
  }
}

// The sha256 of every file of ours that a pairing's agents load (networks and
// hand-guessing models), by the path written in the config.
export function filesOf(config) {
  const out = {};
  for (const p of config.pairings)
    for (const spec of [p.agent, p.opponent])
      for (const [file] of spec.matchAll(/[\w./-]+\.json/g)) {
        const path = resolve(ROOT, file);
        if (!out[file] && existsSync(path)) out[file] = createHash("sha256").update(readFileSync(path)).digest("hex");
      }
  return out;
}

const said = (cmd, args) => {
  try {
    return execFileSync(cmd, args, { stdio: ["ignore", "pipe", "ignore"] }).toString().trim();
  } catch {
    return null;
  }
};

// What plays: our commit and files, the competition's, and the programs.
function softwareOf(config, { cache, bots }) {
  return {
    repository: commitOf(ROOT),
    uncommitted: uncommitted(ROOT),
    files: filesOf(config),
    OpenGuanDan: commitOf(join(cache, "OpenGuanDan")),
    guandan_mcc: commitOf(join(cache, "guandan_mcc")),
    ...(config.pairings.some((p) => [p.agent, p.opponent].some((x) => bots[x.replace(/^bot:/, "")]?.repo === "Danzero_plus")) && {
      Danzero_plus: commitOf(join(cache, "Danzero_plus")),
    }),
    node: process.version,
    python: execFileSync("python3", ["--version"]).toString().trim(),
    numpy: said("python3", ["-c", "import numpy; print(numpy.__version__)"]),
    java: said("java", ["--version"])?.split("\n")[0] ?? null,
    cpu: cpus()[0]?.model ?? null,
  };
}

const changed = (a, b) => JSON.stringify(a) !== JSON.stringify(b);

// The software of each earlier start of a resumed run; a line cut off by a
// stop is left out.
export function savedStarts(file) {
  if (!existsSync(file)) return [];
  return readFileSync(file, "utf8")
    .split("\n")
    .filter((l) => l.startsWith('{"started":'))
    .flatMap((l) => {
      try {
        return [JSON.parse(l)];
      } catch {
        return [];
      }
    });
}

async function main() {
  const { values } = parseArgs({
    options: {
      config: { type: "string", default: join(HERE, "baseline.json") },
      cache: { type: "string", default: join(ROOT, ".cache/benchmark") },
      jobs: { type: "string", default: "4" },
      out: { type: "string", default: join(ROOT, "results/benchmark/baseline.json") },
      only: { type: "string" },
      // Save each finished match to <out without .json>.partial.jsonl and,
      // when started again after a stop, play only the matches not saved
      // there. Every match is fixed by its seeds, so the results are the same
      // as one unbroken run, if the code and config have not changed in
      // between; "minutes" then counts the last start only.
      resume: { type: "boolean", default: false },
    },
  });
  const config = JSON.parse(readFileSync(values.config, "utf8"));
  if (values.only) config.pairings = config.pairings.filter((p) => pairingName(p).includes(values.only));
  const cache = resolve(values.cache);
  const bots = JSON.parse(readFileSync(join(HERE, "bots.json"), "utf8"));
  const matches = matchList(config, { cache, bots });
  const partial = values.out.replace(/\.json$/, "") + ".partial.jsonl";
  const saved = values.resume ? savedResults(partial, matches) : [];
  const done = new Set(saved.map((r) => r.id));
  const software = softwareOf(config, { cache, bots }),
    starts = values.resume ? savedStarts(partial) : [];
  const todo = matches.filter((m) => !done.has(m.id));
  let save;
  if (values.resume) {
    mkdirSync(dirname(partial), { recursive: true });
    // A line cut off by a stop gets its end, so the next result starts afresh.
    const text = existsSync(partial) ? readFileSync(partial, "utf8") : "";
    if (text && !text.endsWith("\n")) appendFileSync(partial, "\n");
    save = (r) => appendFileSync(partial, JSON.stringify(r) + "\n");
    save({ started: new Date().toISOString(), software });
    if (saved.length) process.stderr.write(`resuming: ${saved.length} of ${matches.length} matches saved in ${partial}\n`);
  }
  const jobs = Math.max(1, Number(values.jobs));
  const temp = mkdtempSync(join(tmpdir(), "guandan-benchmark-"));
  const t0 = Date.now();
  let results;
  try {
    const chunks = Array.from({ length: jobs }, () => []);
    todo.forEach((m, i) => chunks[i % jobs].push({ id: m.id, seed: m.seed, seats: m.seats }));
    const base = {
      ogd: join(cache, "OpenGuanDan", "guandan-java"),
      maxHands: config.maxHands ?? 500,
      timeout: config.timeout ?? 900,
    };
    const parts = await Promise.all(
      chunks.filter((c) => c.length).map((c, i) => runJob({ ...base, matches: c }, join(temp, `job${i}.json`), save)),
    );
    results = [...saved, ...parts.flat()];
  } finally {
    rmSync(temp, { recursive: true, force: true });
  }
  const order = new Map(matches.map((m, i) => [m.id, i]));
  results.sort((a, b) => order.get(a.id) - order.get(b.id));
  const summary = summarise(config, matches, results);
  // Every match of a pairing in error is a broken setup, not a result: save
  // nothing as finished, and let --resume play those matches again.
  const broken = summary.filter((s) => s.matches === 0 && s.errors.length);
  if (broken.length) {
    if (values.resume) {
      const failed = new Set(broken.flatMap((s) => s.errors.map((e) => e.id)));
      const lines = readFileSync(partial, "utf8").split("\n").filter((l) => l.trim());
      writeFileSync(partial, lines.filter((l) => !failed.has(lineId(l))).map((l) => l + "\n").join(""));
    }
    throw Error(`No match could be played: ${broken.map((s) => `${s.pairing} (${s.errors[0].error})`).join("; ")}`);
  }
  const atEnd = softwareOf(config, { cache, bots });
  const out = {
    config,
    software,
    // Seats start afresh for every match, so code changed during a run also
    // changed the players.
    ...(changed(software, atEnd) && { softwareAtEnd: atEnd }),
    ...(starts.length && { earlierStarts: starts }),
    minutes: (Date.now() - t0) / 60000,
    ...(saved.length && { resumedWith: saved.length }),
    summary,
    matches: results.map((r) => {
      const { seats, ...rest } = r;
      return rest;
    }),
  };
  mkdirSync(dirname(values.out), { recursive: true });
  writeFileSync(values.out, JSON.stringify(out, null, 1) + "\n");
  writeFileSync(values.out.replace(/\.json$/, ".md"), table(summary));
  if (values.resume) rmSync(partial, { force: true });
  process.stdout.write(table(summary));
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) await main();
