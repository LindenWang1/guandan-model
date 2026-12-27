// Whole-match evaluation: agent A against agent B over duplicate matches.
//
//   node agents/matcheval.mjs <A> <B> [--matches 100] [--first 700000]
//        [--ruleset official] [--max-hands 80] [--out results.json]
//
// Agents: easy | normal | hard | expert (the game's built-in levels, which
// pay and return tribute as the web game does), neural2:<weights.json>, or
// any other agent of agents/tournament.mjs, such as the published
// single-hand network as neural-pass:models/selfplay-phase6.json: it plays
// the cards, pays tribute as the built-in levels do, and returns it as they
// do too, unless it plans its return (expert-planned, search and deep). Search
// on top of a network (step 5, agents/netsearch.mjs) is
// netsearch:weights=<file>,belief=<file>,budget=200,... with the options of
// DEFAULT_NETSEARCH.
//
// --jobs N splits the matches over N processes and joins their rows in seed
// order; every agent it accepts then decides from the position alone, so the
// result is the same as one process. Two kinds of agent draw from one stream
// for the whole run and are refused: search without positional=1, and deep
// unless worlds=0 (it then samples nothing). Agents that keep statistics
// (netsearch) add them to the output as "stats", summed over the processes.
//
// Each match seed is played twice, with A as team 0 and then as team 1, so
// both sides get the same deals while the play is the same. A match is won
// by passing A, or at the hand limit by the higher level (equal levels are a
// draw). Match seeds start at 700,000 by default: inside the evaluation
// range (below 1,000,000) and apart from every earlier result's deals.

import { execFile } from "node:child_process";
import { readFileSync, writeFileSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { promisify } from "node:util";
import { seeded } from "../game/ai/arena.mjs";
import { wilson } from "../benchmark/stats.mjs";
import { defaultReturnChoice } from "../rules/competition.mjs";
import { playMatch } from "./matchplay.mjs";
import { loadNet2, makeAgent2 } from "./neural2.mjs";
import { netSearchFromSpec } from "./netsearch.mjs";
import { makeAgent } from "./tournament.mjs";

const BUILT_IN = ["easy", "normal", "hard", "expert"];

export function makeMatchAgent(spec) {
  if (BUILT_IN.includes(spec)) return spec;
  const [kind, path] = spec.split(/:(.*)/s);
  if (kind === "neural2") return makeAgent2(loadNet2(JSON.parse(readFileSync(path, "utf8"))));
  if (kind === "netsearch") return netSearchFromSpec(path, (f) => JSON.parse(readFileSync(f, "utf8")));
  const play = makeAgent(spec, 1); // throws on an unknown agent
  if (typeof play === "string") return play;
  return {
    play,
    tributeChoice: (g, p, options) => options[0],
    returnChoice: play.returnChoice ?? ((g, p, options) => defaultReturnChoice(g, null, options)),
  };
}

export function evaluate(a, b, { matches = 100, first = 700000, ruleset = "official", maxHands = 80 } = {}) {
  const A = makeMatchAgent(a),
    B = makeMatchAgent(b);
  const rows = [];
  for (let i = 0; i < matches; i++) {
    const seed = first + i;
    for (const aTeam of [0, 1]) {
      const teams = aTeam === 0 ? [A, B] : [B, A];
      const r = playMatch(seed, teams, { ruleset, maxHands, aiRandom: seeded(seed ^ 0x9e3779b9) });
      rows.push({
        seed,
        aTeam,
        result: r.winner === null ? "draw" : r.winner === aTeam ? "win" : "loss",
        by: r.by,
        hands: r.hands,
        levels: [r.levels[aTeam], r.levels[1 - aTeam]],
      });
    }
  }
  const out = { a, b, ruleset, maxHands, first, matches, summary: summarize(rows), rows };
  const stats = { a: A.stats, b: B.stats };
  if (stats.a || stats.b) out.stats = stats;
  return out;
}

// The same evaluation split over `jobs` processes (consecutive seed ranges).
export async function evaluateJobs(a, b, { matches = 100, first = 700000, ruleset = "official", maxHands = 80, jobs = 1 } = {}) {
  for (const spec of [a, b]) {
    if (/^search(:|$)/.test(spec) && !/[:,]positional=1(,|$)/.test(spec))
      throw Error(`--jobs needs positional=1 for ${spec}`);
    if (/^deep(:|$)/.test(spec) && !/[:,]worlds=0(,|$)/.test(spec))
      throw Error(`--jobs would change the deals that ${spec} samples: leave it out, or give worlds=0`);
  }
  const dir = mkdtempSync(join(tmpdir(), "matcheval-")),
    run = promisify(execFile),
    script = fileURLToPath(import.meta.url),
    per = Math.ceil(matches / jobs),
    parts = [];
  for (let j = 0; j * per < matches; j++) {
    const n = Math.min(per, matches - j * per),
      file = join(dir, `part${j}.json`);
    parts.push(
      run(process.execPath, [script, a, b, "--matches", String(n), "--first", String(first + j * per),
        "--ruleset", ruleset, "--max-hands", String(maxHands), "--out", file], { maxBuffer: 1 << 24 }).then(() =>
        JSON.parse(readFileSync(file, "utf8")),
      ),
    );
  }
  const results = await Promise.all(parts);
  rmSync(dir, { recursive: true, force: true });
  const rows = results.flatMap((r) => r.rows);
  const out = { a, b, ruleset, maxHands, first, matches, summary: summarize(rows), rows };
  if (results.some((r) => r.stats)) out.stats = sumStats(results.map((r) => r.stats ?? {}));
  return out;
}

function sumStats(list) {
  const out = {};
  for (const side of ["a", "b"]) {
    const parts = list.map((s) => s[side]).filter(Boolean);
    if (!parts.length) continue;
    out[side] = {};
    for (const k of Object.keys(parts[0]))
      out[side][k] = k.startsWith("max") ? Math.max(...parts.map((x) => x[k])) : parts.reduce((t, x) => t + x[k], 0);
  }
  return out;
}

export function summarize(rows) {
  const n = rows.length,
    wins = rows.filter((r) => r.result === "win").length,
    draws = rows.filter((r) => r.result === "draw").length,
    decided = n - draws;
  const ci = wilson(wins, decided);
  return {
    matches: n,
    wins,
    losses: decided - wins,
    draws,
    winRate: ci.rate,
    low: ci.low,
    high: ci.high,
    meanHands: rows.reduce((s, r) => s + r.hands, 0) / Math.max(n, 1),
    passedA: rows.filter((r) => r.by === "A").length,
  };
}

function opts(argv) {
  const pos = [],
    o = {};
  for (let i = 0; i < argv.length; i++)
    if (argv[i].startsWith("--")) o[argv[i].slice(2)] = argv[++i];
    else pos.push(argv[i]);
  return { pos, o };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { pos, o } = opts(process.argv.slice(2));
  if (pos.length !== 2) throw Error("Usage: node agents/matcheval.mjs <A> <B> [options]");
  const t0 = Date.now();
  const settings = {
    matches: Number(o.matches ?? 100),
    first: Number(o.first ?? 700000),
    ruleset: o.ruleset ?? "official",
    maxHands: Number(o["max-hands"] ?? 80),
  };
  const jobs = Number(o.jobs ?? 1);
  const out = jobs > 1 ? await evaluateJobs(pos[0], pos[1], { ...settings, jobs }) : evaluate(pos[0], pos[1], settings);
  out.seconds = (Date.now() - t0) / 1000;
  const s = out.summary;
  console.log(
    `${pos[0]} vs ${pos[1]}: ${s.wins}-${s.losses}-${s.draws} ` +
      `(win rate ${(100 * s.winRate).toFixed(1)}%, ${(100 * s.low).toFixed(1)}% to ${(100 * s.high).toFixed(1)}%), ` +
      `${s.meanHands.toFixed(1)} hands a match, ${out.seconds.toFixed(0)} s`,
  );
  if (o.out) {
    mkdirSync(dirname(o.out), { recursive: true });
    writeFileSync(o.out, JSON.stringify(out, null, 2) + "\n");
  }
}
