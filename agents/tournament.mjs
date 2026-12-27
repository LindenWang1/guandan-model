// Tournament: duplicate matches between any two agents, with per-deal results
// for confidence intervals.
//
//   node agents/tournament.mjs <agentA> <agentB> --deals 400 [--first 1]
//        [--levels 2|random] [--workers 4] [--out results.json]
//        [--trace predictions.csv]
//
// Agents: easy | normal | hard | expert (the game's built-in levels),
//         search[:worlds=16,candidates=4,margin=0.15,z=2,maxCards=12,...]
//           (any option of DEFAULT_SEARCH in search.mjs; net=<weights.json>
//           with netCandidates=<k> or netRollout=1 lets a network guide it;
//           sampler=learned,belief=<model.json> deals the hidden cards from
//           the hand-guessing model),
//         deep[:weights=<numbers.json>,belief=<model.json>,net=<net.json>,...]
//           (any option of DEFAULT_DEEP in deepsearch.mjs; worlds=0 plays the
//           weights and the network without search; see ml/DEEP.md),
//         neural:<weights.json>,
//         neural-pass:<weights.json> (the same network, but it always passes
//           when its partner is winning the trick, like the built-in levels),
//         neural-coop:<levels>:<weights.json> (it passes when its partner is
//           winning the trick unless taking over is expected to gain more
//           than <levels> per hand),
//         neural-finish:<k>:<weights.json> (it passes when its partner is
//           winning the trick unless a play leaves k or fewer plays to finish),
//         neural-finishnb:<k>:<weights.json> (the same, but it never takes
//           over with a bomb unless the bomb empties its hand),
//         expert-nobombout (Expert, but it never goes out with a bomb over a
//           partner who is winning the trick; it passes instead),
//         expert-planned (Expert; in whole matches it also plans which card
//           to hand back after a tribute)
//
// Each deal is played twice, once with A in seats 0/2 and once in seats 1/3,
// so both teams get the same cards (the same method as game/ai/arena.mjs, which this
// reproduces exactly for built-in levels at level 2). A deal's score is A's
// average net levels over its two hands, so deals are independent units and a
// t-interval over deals gives a fair 95% confidence interval.

import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { availableParallelism } from "node:os";
import {
  Worker,
  isMainThread,
  parentPort,
  workerData,
} from "node:worker_threads";
import { Game, chooseAI } from "../fast/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { DEFAULT_DEEP, makeDeepSearch } from "./deepsearch.mjs";
import { DEFAULT_SEARCH, makeSearch, plannedReturn } from "./search.mjs";
import { loadNet, neuralPolicy, isBomb } from "./neural.mjs";
import { loadBelief } from "./belief.mjs";

const BUILT_IN = ["easy", "normal", "hard", "expert"];
const netCache = new Map();

const network = (path) => {
  if (!netCache.has(path))
    netCache.set(path, loadNet(JSON.parse(readFileSync(path, "utf8"))));
  return netCache.get(path);
};

const beliefCache = new Map();
const beliefModel = (path) => {
  if (!beliefCache.has(path))
    beliefCache.set(path, loadBelief(JSON.parse(readFileSync(path, "utf8"))));
  return beliefCache.get(path);
};

// Expert's scoring numbers from a JSON file, read once.
const weightFiles = new Map();
const weightsFile = (path) => {
  if (!weightFiles.has(path)) weightFiles.set(path, JSON.parse(readFileSync(path, "utf8")));
  return weightFiles.get(path);
};

// A fresh policy per hand, seeded by the deal, so results never depend on how
// deals are split across workers.
// trace: an array that a neural agent fills with its predictions (neuralPolicy).
export function makeAgent(spec, seed, trace = null) {
  if (BUILT_IN.includes(spec)) return spec;
  if (spec === "expert-nobombout") {
    // Phase 2 idea 7: Expert passes to a winning partner except to go out, and
    // this version does not go out over its partner with a bomb either.
    const policy = (g, p) => {
      const m = chooseAI(g, p, "expert");
      return m && g.trick && g.trick.player % 2 === p % 2 && isBomb(m)
        ? null
        : m;
    };
    policy.label = spec;
    return policy;
  }
  if (spec === "expert-planned") {
    // Expert, handing back the tribute card that hurts its plan least, as the
    // web game's online bots do. The same as expert on single hands.
    const policy = (g, p) => chooseAI(g, p, "expert");
    policy.label = spec;
    policy.returnChoice = plannedReturn;
    return policy;
  }
  const [kind, rest = ""] = spec.split(/:(.*)/s);
  if (kind === "search") {
    const opts = {};
    for (const kv of rest.split(",").filter(Boolean)) {
      const [k, v] = kv.split("=");
      opts[k] = Number.isNaN(Number(v)) ? v : Number(v);
    }
    if (opts.net) opts.net = network(opts.net);
    if (opts.belief) opts.belief = beliefModel(opts.belief);
    for (const k of Object.keys(opts)) if (!(k in DEFAULT_SEARCH)) throw Error(`Unknown search option ${k}`);
    return makeSearch(opts, seeded(seed ^ 0x2545f491));
  }
  if (kind === "deep") {
    const opts = {};
    for (const kv of rest.split(",").filter(Boolean)) {
      const [k, v] = kv.split("=");
      opts[k] = Number.isNaN(Number(v)) ? v : Number(v);
    }
    if (opts.belief) opts.belief = beliefModel(opts.belief);
    if (opts.weights) opts.weights = weightsFile(opts.weights);
    if (opts.net) opts.net = weightsFile(opts.net);
    for (const k of Object.keys(opts)) if (!(k in DEFAULT_DEEP)) throw Error(`Unknown deep search option ${k}`);
    return makeDeepSearch(opts, seeded(seed ^ 0x2545f491));
  }
  if (kind.startsWith("neural")) {
    // neural-coop:<levels>:<path> lets the partner keep a trick unless taking
    // over is expected to gain more than <levels> (see neuralPolicy).
    // neural-finish:<k>:<path> takes over only with a play that leaves k or
    // fewer plays to finish; neural-finishnb:<k>:<path> also never takes over
    // with a bomb unless the bomb empties its hand.
    let path = rest,
      takeover,
      takeoverPlays;
    const takeoverNoBomb = kind === "neural-finishnb";
    if (kind === "neural-pass") takeover = Infinity;
    else if (["neural-coop", "neural-finish", "neural-finishnb"].includes(kind)) {
      const [t, p] = rest.split(/:(.*)/s);
      if (kind === "neural-coop") takeover = Number(t);
      else takeoverPlays = Number(t);
      path = p;
    } else if (kind !== "neural") throw Error(`Unknown agent: ${spec}`);
    return neuralPolicy(network(path), {
      takeover,
      takeoverPlays,
      takeoverNoBomb,
      trace,
    });
  }
  throw Error(`Unknown agent: ${spec}`);
}

export const levelFor = (deal, levels) =>
  levels === "random"
    ? 2 + ((Math.imul(deal, 2654435761) >>> 0) % 13)
    : Number(levels);

// With trace, each hand also lists A's predictions (a neural A only). A
// search A also reports its counts of decisions, searches and switches.
export function playDeal(deal, a, b, levels = "2", trace = false) {
  const level = levelFor(deal, levels);
  const hands = [];
  for (const swap of [false, true]) {
    const predictions = trace ? [] : null;
    const agents = swap
      ? [makeAgent(b, deal), makeAgent(a, deal, predictions)]
      : [makeAgent(a, deal, predictions), makeAgent(b, deal)];
    // Same streams as game/ai/arena.mjs, so built-in matchups reproduce it exactly.
    const aiRandom = seeded(deal ^ 0x9e3779b9);
    const g = new Game({ random: seeded(deal), manualTribute: true });
    g.levels = [level, level];
    g.deal();
    let steps = 0;
    while (g.phase === "playing" && steps++ < 3000) {
      const p = g.turn,
        ai = agents[p % 2],
        m = typeof ai === "function" ? ai(g, p) : chooseAI(g, p, ai, aiRandom);
      if (m)
        g.play(
          p,
          m.cards.map((c) => c.id),
          m.key,
        );
      else g.pass(p);
    }
    if (!["round-over", "game-over"].includes(g.phase))
      throw Error(`Hand did not finish: deal ${deal}`);
    const aTeam = swap ? 1 : 0,
      r = g.result;
    const aAgent = agents[aTeam];
    hands.push({
      aWon: r.winner === aTeam,
      net: (r.winner === aTeam ? 1 : -1) * r.delta,
      partnerPlace: r.partnerPlace,
      ...(trace ? { predictions } : {}),
      ...(aAgent.stats ? { searchStats: { ...aAgent.stats } } : {}),
    });
  }
  return {
    deal,
    level,
    hands,
    score: (hands[0].net + hands[1].net) / 2,
    wins: hands.filter((h) => h.aWon).length,
  };
}

// Student t critical value for a two-sided 95% interval: exact for 1-4
// degrees of freedom, a Cornish-Fisher expansion (error < 0.001) above that.
export function t95(df) {
  const exact = [Infinity, 12.7062, 4.3027, 3.1824, 2.7764];
  if (df < exact.length) return exact[Math.max(0, df)];
  const z = 1.959964;
  return (
    z +
    (z ** 3 + z) / (4 * df) +
    (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2) +
    (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3) +
    (79 * z ** 9 + 776 * z ** 7 + 1482 * z ** 5 - 1920 * z ** 3 - 945 * z) /
      (92160 * df ** 4)
  );
}

export function summarize(rows, a, b) {
  const n = rows.length;
  const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
  const sd = (xs, m) =>
    Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / (xs.length - 1));
  const scores = rows.map((r) => r.score),
    winRates = rows.map((r) => r.wins / 2);
  const m = mean(scores),
    w = mean(winRates),
    t = t95(n - 1);
  const ms = sd(scores, m) / Math.sqrt(n),
    ws = sd(winRates, w) / Math.sqrt(n);
  return {
    a,
    b,
    deals: n,
    hands: 2 * n,
    winRate: w,
    winRateCI: [w - t * ws, w + t * ws],
    netLevelsPerHand: m,
    netLevelsCI: [m - t * ms, m + t * ms],
  };
}

if (!isMainThread) {
  const { deals, a, b, levels, trace } = workerData;
  for (const d of deals) parentPort.postMessage(playDeal(d, a, b, levels, trace));
} else if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const pos = [],
    opt = {};
  const v = process.argv.slice(2);
  for (let i = 0; i < v.length; i++)
    if (v[i].startsWith("--")) opt[v[i].slice(2)] = v[++i];
    else pos.push(v[i]);
  const [a = "expert", b = "hard"] = pos;
  const n = Number(opt.deals || 200),
    first = Number(opt.first || 1),
    levels = opt.levels || "2",
    workers = Math.min(Number(opt.workers || availableParallelism()), n);
  const t0 = Date.now();
  const all = Array.from({ length: n }, (_, i) => first + i);
  const rows = [];
  await Promise.all(
    Array.from({ length: workers }, (_, k) => {
      const w = new Worker(new URL(import.meta.url), {
        workerData: {
          deals: all.filter((_, i) => i % workers === k),
          a,
          b,
          levels,
          trace: Boolean(opt.trace),
        },
      });
      w.on("message", (r) => rows.push(r));
      return new Promise((res, rej) => {
        w.on("error", rej);
        w.on("exit", res);
      });
    }),
  );
  rows.sort((x, y) => x.deal - y.deal);
  if (opt.trace) {
    // One line per prediction: the deal, which hand of it, the cards A held,
    // the network's predicted result and how the hand ended for A's team.
    const lines = ["deal,hand,cards,predicted,actual"];
    for (const r of rows)
      r.hands.forEach((h, i) => {
        for (const t of h.predictions)
          lines.push(`${r.deal},${i},${t.cards},${t.predicted.toFixed(4)},${h.net}`);
        delete h.predictions;
      });
    writeFileSync(opt.trace, lines.join("\n") + "\n");
  }
  const s = summarize(rows, a, b);
  s.levels = levels;
  s.firstDeal = first;
  s.seconds = (Date.now() - t0) / 1000;
  s.workers = workers;
  if (opt.out)
    writeFileSync(opt.out, JSON.stringify({ summary: s, rows }) + "\n");
  const pct = (x) => (100 * x).toFixed(1);
  console.log(
    `${a} vs ${b}: ${s.hands} hands (${n} deals, level ${levels}), ${a} wins ${pct(s.winRate)}% ` +
      `[${pct(s.winRateCI[0])}, ${pct(s.winRateCI[1])}], net levels/hand ${s.netLevelsPerHand.toFixed(3)} ` +
      `[${s.netLevelsCI[0].toFixed(3)}, ${s.netLevelsCI[1].toFixed(3)}] (${s.seconds.toFixed(0)} s)`,
  );
}
