// Whole-match evaluation: agent A against agent B over duplicate matches.
//
//   node agents/matcheval.mjs <A> <B> [--matches 100] [--first 700000]
//        [--ruleset official] [--max-hands 80] [--out results.json]
//
// Agents: easy | normal | hard | expert (the game's built-in levels, which
// pay and return tribute as the web game does), neural2:<weights.json>, or
// any other agent of agents/tournament.mjs, such as the published
// single-hand network as neural-pass:models/selfplay-phase6.json: it plays
// the cards, and pays and returns tribute as the built-in levels do.
//
// Each match seed is played twice, with A as team 0 and then as team 1, so
// both sides get the same deals while the play is the same. A match is won
// by passing A, or at the hand limit by the higher level (equal levels are a
// draw). Match seeds start at 700,000 by default: inside the evaluation
// range (below 1,000,000) and apart from every earlier result's deals.

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { pathToFileURL } from "node:url";
import { seeded } from "../game/ai/arena.mjs";
import { wilson } from "../benchmark/stats.mjs";
import { defaultReturnChoice } from "../rules/competition.mjs";
import { playMatch } from "./matchplay.mjs";
import { loadNet2, makeAgent2 } from "./neural2.mjs";
import { makeAgent } from "./tournament.mjs";

const BUILT_IN = ["easy", "normal", "hard", "expert"];

export function makeMatchAgent(spec) {
  if (BUILT_IN.includes(spec)) return spec;
  const [kind, path] = spec.split(/:(.*)/s);
  if (kind === "neural2") return makeAgent2(loadNet2(JSON.parse(readFileSync(path, "utf8"))));
  const play = makeAgent(spec, 1); // throws on an unknown agent
  if (typeof play === "string") return play;
  return {
    play,
    tributeChoice: (g, p, options) => options[0],
    returnChoice: (g, p, options) => defaultReturnChoice(g, null, options),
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
  return { a, b, ruleset, maxHands, first, matches, summary: summarize(rows), rows };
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
  const out = evaluate(pos[0], pos[1], {
    matches: Number(o.matches ?? 100),
    first: Number(o.first ?? 700000),
    ruleset: o.ruleset ?? "official",
    maxHands: Number(o["max-hands"] ?? 80),
  });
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
