// Replays the opening deals of committed tournament results with the
// current agents and checks that every deal comes out exactly as recorded.
//
//   node fast/reproduce.mjs [--deals 20] [--search-deals 4] [--out file]
//
// The results under results/ were produced with the agents importing the
// pinned engine in game/dist. The agents now import fast/dist, so replaying
// those deals and getting the same rows shows, end to end, that nothing an
// agent does has changed: same deals, same plays, same winners, same scores.
// Files whose agents use weights that are not committed (runs/...) are
// skipped, as are duplicates of the same matchup and deals.

import { readFileSync, writeFileSync, mkdirSync, readdirSync, statSync, existsSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { playDeal } from "../agents/tournament.mjs";

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
};
const DEALS = Number(opt("deals", 20));
const SEARCH_DEALS = Number(opt("search-deals", 4));
const OUT = opt("out", "results/fast/reproduce.json");

const files = [];
const walk = (dir) => {
  for (const name of readdirSync(dir).sort()) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path);
    else if (name.endsWith(".json")) files.push(path);
  }
};
walk("results");

const weights = (spec) => spec.match(/[\w./-]+\.json/g) ?? [];
const seen = new Set();
const report = [];
let problems = 0;
for (const path of files) {
  let data;
  try {
    data = JSON.parse(readFileSync(path, "utf8"));
  } catch {
    continue;
  }
  const s = data?.summary;
  if (!s || typeof s.a !== "string" || !Array.isArray(data.rows)) continue;
  if (relative("results", path).startsWith("fast")) continue;
  const specs = [s.a, s.b];
  if (specs.some((x) => weights(x).some((w) => !w.startsWith("models/") || !existsSync(w)))) continue;
  const levels = String(s.levels ?? data.rows[0].level);
  const isSearch = specs.some((x) => x.startsWith("search"));
  const n = Math.min(data.rows.length, isSearch ? SEARCH_DEALS : DEALS);
  const key = `${s.a}|${s.b}|${levels}|${data.rows[0].deal}|${n}`;
  if (seen.has(key)) continue;
  seen.add(key);
  const t = performance.now();
  let same = 0;
  const differ = [];
  for (const recorded of data.rows.slice(0, n)) {
    const row = playDeal(recorded.deal, s.a, s.b, levels);
    // Compare what was recorded; newer code may add fields (search counts).
    const hands = row.hands.map((h, i) =>
      Object.fromEntries(Object.keys(recorded.hands[i]).map((k) => [k, h[k]])),
    );
    const replay = { ...Object.fromEntries(Object.keys(recorded).map((k) => [k, row[k]])), hands };
    if (isDeepStrictEqual(replay, recorded)) same++;
    else differ.push(recorded.deal);
  }
  problems += differ.length;
  const entry = {
    file: path,
    a: s.a,
    b: s.b,
    levels,
    deals: n,
    same,
    differ: differ.slice(0, 10),
    seconds: +((performance.now() - t) / 1000).toFixed(1),
  };
  report.push(entry);
  console.log(`${same === n ? "ok  " : "DIFF"} ${path} (${same}/${n}, ${entry.seconds} s)`);
}
const out = {
  files: report.length,
  deals: report.reduce((t, e) => t + e.deals, 0),
  differ: problems,
  report,
};
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, JSON.stringify(out, null, 2) + "\n");
console.log(`${out.files} files, ${out.deals} deals, ${out.differ} differ`);
if (problems) process.exit(1);
