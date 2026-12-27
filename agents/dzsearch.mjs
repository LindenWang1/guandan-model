// Search on top of DanZero's published network (step 5 of the analysis
// plan in the review, "search on DanZero").
//
// The same idea as agents/netsearch.mjs, on DanZero's network
// (agents/danzero.mjs) instead of ours. At each play choice with two or more
// legal actions, this agent
//   1. lists candidates: DanZero's own pick first, then its next best
//      actions by value, up to `candidates`, and passing when it is allowed
//      and not already listed (with `pass`). The actions are the platform's
//      (agents/danzero.mjs legalActions lists every choice of cards, as
//      OpenGuanDan does; benchmark/dzparity.mjs checks that the card sets
//      and the network's choice over them are DanZero's own), so a decision
//      where search keeps the pick is DanZero's move;
//   2. samples `worlds` deals of the hidden cards from our hand-guessing
//      model (agents/belief.mjs, `sampler: "learned"`) or uniformly, both
//      keeping the facts listed at constraints() there;
//   3. in each deal plays every candidate and finishes the hand with
//      DanZero's network in all four seats (it never reads the real hidden
//      hands);
//   4. scores each candidate by the hand's change in the team's lead in
//      levels (handValue, agents/matchplay.mjs), paired across candidates on
//      the same deals, and keeps DanZero's pick unless another candidate is
//      ahead by more than `margin` and by more than `z` standard errors of
//      the paired difference, as netsearch does (z = 1, the step 5 setting,
//      fixed before any scored game). A play-out still going after
//      `maxMoves` moves counts 0 (stats.truncated counts them).
//
// One difference from netsearch: all play-outs of a decision move forward
// together, one simulated move each per round, so that every round is one
// batch for the network, which runs in numpy in a separate process
// (benchmark/dzserver.py, about 40 times faster than in Node). The work per
// decision is therefore fixed by the number of deals, not by a budget of
// simulated moves: `worlds` deals, always all of them. It searches only
// with `maxCards` cards or fewer in hand, and never for one legal action.
// Tribute and return are DanZero's own fixed rules (the seat applies them).
//
// Randomness comes from a stream seeded by the position itself
// (positionSeed of agents/simulate.mjs) and `seed`, so a run reproduces exactly.

import { execFileSync, spawn } from "node:child_process";
import { closeSync, existsSync, mkdtempSync, openSync, readSync, rmSync, writeSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { seeded } from "../game/ai/arena.mjs";
import { beliefProbs, constraints, loadBelief, sampleLearned, sampleUniform } from "./belief.mjs";
import { DZ_STATE_DIM, actionFeatures, argmax, backIndex, events, legalActions, recordPlay, stateFeatures } from "./danzero.mjs";
import { codeOf } from "../benchmark/wire.mjs";
import { handValue } from "./matchplay.mjs";
import { gatedBest, positionSeed, simulation } from "./simulate.mjs";

export const DEFAULT_DZSEARCH = Object.freeze({
  sampler: "learned",
  worlds: 16,
  candidates: 2,
  pass: 1,
  margin: 0,
  z: 1,
  maxCards: 27,
  maxMoves: 400, // a play-out longer than this counts as 0 (never seen)
  seed: 0,
  tributeTop: 0, // as in netsearch
  strictGate: 0, // as in netsearch
});

// A numpy process that values batches of positions (benchmark/dzserver.py).
export function startDzServer({ model, python = "python3" } = {}) {
  if (!existsSync(model)) throw Error(`${model} not found: run sh benchmark/fetch.sh`);
  const dir = mkdtempSync(join(tmpdir(), "dzserver-"));
  const req = join(dir, "requests"),
    ans = join(dir, "answers");
  execFileSync("mkfifo", [req, ans]);
  const script = fileURLToPath(new URL("../benchmark/dzserver.py", import.meta.url));
  const child = spawn(python, ["-I", script, "--model", model, "--requests", req, "--answers", ans], {
    stdio: ["ignore", "ignore", "inherit"],
  });
  if (child.pid === undefined) {
    child.on("error", () => {});
    rmSync(dir, { recursive: true, force: true });
    throw Error(`${python} did not start`);
  }
  // Python opens the pipes before it loads anything, so these two calls cannot
  // wait forever, and if it then fails, reading its answer finds the pipe closed.
  const wfd = openSync(req, "w");
  const rfd = openSync(ans, "r");
  // Open pipes need no names, and the server alone does not keep Node running:
  // it ends when the request pipe closes, however this process ends.
  rmSync(dir, { recursive: true, force: true });
  child.unref();
  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    try {
      const end = Buffer.alloc(8);
      writeSync(wfd, end);
    } catch {}
    try {
      closeSync(wfd);
      closeSync(rfd);
    } catch {}
    child.kill();
  };
  process.on("exit", close);
  // positions: [{ state: Float32Array(513), actions: Float32Array(54)[] }]
  // Returns one Float32Array of values per position.
  const values = (positions) => {
    const S = positions.length;
    const R = positions.reduce((n, x) => n + x.actions.length, 0);
    const buf = Buffer.alloc(8 + 4 * DZ_STATE_DIM * S + 4 * S + 54 * R);
    buf.writeInt32LE(S, 0);
    buf.writeInt32LE(R, 4);
    let o = 8;
    for (const x of positions) {
      Buffer.from(x.state.buffer, x.state.byteOffset, 4 * DZ_STATE_DIM).copy(buf, o);
      o += 4 * DZ_STATE_DIM;
    }
    for (const x of positions) {
      buf.writeInt32LE(x.actions.length, o);
      o += 4;
    }
    for (const x of positions)
      for (const a of x.actions) {
        for (let k = 0; k < 54; k++) buf.writeInt8(a[k], o + k);
        o += 54;
      }
    let w = 0;
    while (w < buf.length) w += writeSync(wfd, buf, w, buf.length - w);
    const out = Buffer.alloc(4 * R);
    let r = 0;
    while (r < out.length) {
      const n = readSync(rfd, out, r, out.length - r, null);
      if (n === 0) throw Error("dzserver closed");
      r += n;
    }
    const all = new Float32Array(out.buffer, out.byteOffset, R);
    const res = [];
    let k = 0;
    for (const x of positions) {
      res.push(all.slice(k, k + x.actions.length));
      k += x.actions.length;
    }
    return res;
  };
  return { values, close };
}

// Returns { play, stats }: play(g, p) is DanZero's choice with search on top.
// server: from startDzServer; belief: from loadBelief (for "learned").
export function makeDzSearch(server, belief, options = {}) {
  const cfg = { ...DEFAULT_DZSEARCH, ...options };
  if (cfg.sampler === "learned" && !belief) throw Error("The learned sampler needs a hand-guessing model.");
  if (!["learned", "uniform"].includes(cfg.sampler)) throw Error(`Unknown sampler ${cfg.sampler}`);
  const stats = { decisions: 0, searched: 0, switched: 0, rounds: 0, positions: 0, truncated: 0, ms: 0, maxMs: 0 };
  const position = (g, q, opts) => ({ state: stateFeatures(g, q), actions: opts.map(actionFeatures) });

  const play = (g, p) => {
    stats.decisions++;
    const options = legalActions(g, p);
    if (options.length <= 1) return options[0] ?? null;
    const [v] = server.values([position(g, p, options)]);
    const order = [...v.keys()].sort((a, b) => v[b] - v[a] || a - b);
    const pick = argmax(v);
    if (g.hands[p].length > cfg.maxCards) return options[pick];
    const t0 = performance.now();
    const list = [pick, ...order.filter((i) => i !== pick)].slice(0, Math.max(1, cfg.candidates)).map((i) => options[i]);
    if (cfg.pass && g.trick && !list.includes(null)) list.push(null);
    if (list.length === 1) return list[0];
    stats.searched++;
    const random = seeded(positionSeed(g, p, cfg.seed));
    const cons = constraints(g, p, { tributeTop: cfg.tributeTop === 1 });
    const probs = cfg.sampler === "learned" ? beliefProbs(belief, g, p) : null;
    const team = p % 2,
      before = g.levels.slice();
    const announced = events(g);
    // One simulation per (deal, candidate), all moving forward together.
    const sims = [];
    for (let w = 0; w < cfg.worlds; w++) {
      const hands = probs ? sampleLearned(g, p, probs, random, cons) : sampleUniform(g, p, random, cons);
      list.forEach((m, i) => {
        const sim = simulation(g, hands);
        sim.dzEvents = announced.slice();
        recordPlay(sim, p, m);
        sims.push({ sim, w, i, moves: 0 });
      });
    }
    for (;;) {
      const live = sims.filter((x) => x.sim.phase === "playing" && x.moves < cfg.maxMoves);
      if (!live.length) break;
      const ask = [];
      for (const x of live) {
        const q = x.sim.turn;
        x.opts = legalActions(x.sim, q);
        if (x.opts.length > 1) ask.push(x);
      }
      if (ask.length) {
        const vals = server.values(ask.map((x) => position(x.sim, x.sim.turn, x.opts)));
        ask.forEach((x, k) => (x.choice = argmax(vals[k])));
        stats.positions += ask.length;
      }
      stats.rounds++;
      for (const x of live) {
        const q = x.sim.turn,
          m = x.opts.length > 1 ? x.opts[x.choice] : x.opts[0];
        recordPlay(x.sim, q, m);
        x.moves++;
        x.choice = 0;
      }
    }
    const results = list.map(() => new Array(cfg.worlds).fill(0));
    for (const x of sims) {
      if (x.sim.phase === "playing") stats.truncated++;
      results[x.i][x.w] = x.sim.phase === "playing" ? 0 : handValue(x.sim.result, before, x.sim.levels, team);
    }
    const best = gatedBest(results, cfg.worlds, { margin: cfg.margin, z: cfg.z, strict: cfg.strictGate === 1 });
    if (best !== 0) stats.switched++;
    const ms = performance.now() - t0;
    stats.ms += ms;
    if (ms > stats.maxMs) stats.maxMs = ms;
    return list[best];
  };
  play.label = "dzsearch";
  play.stats = stats;
  return { play, stats };
}

// DanZero's published network as an opponent inside our engine, without
// search (agents/matchplay.mjs --opponents danzero): its plays are the
// network's choice over every legal action, valued in numpy by `server`; it
// pays the first tribute card offered (the client pays the first unless it
// is the level's heart, which our candidates never include) and returns
// tribute by the client's rule (backIndex), its random draws from `random`.
// The game must keep g.dzEvents, as agents/matchplay.mjs does.
export function makeDanZeroAgent(server, random) {
  const RANKS = ["", "", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"];
  const play = (g, p) => {
    const options = legalActions(g, p);
    if (options.length <= 1) return options[0] ?? null;
    const [v] = server.values([{ state: stateFeatures(g, p), actions: options.map(actionFeatures) }]);
    return options[argmax(v)];
  };
  const tributeChoice = (g, p, options) => options[0];
  const returnChoice = (g, p, options) => {
    const msg = {
      curRank: RANKS[g.level],
      handCards: g.hands[p].map(codeOf),
      actionList: options.map((c) => ["back", codeOf(c)[1], [codeOf(c)]]),
    };
    const tributeResult = (g.tributes ?? [])
      .filter((t) => t.kind === "pay")
      .map((t) => [t.from, t.to, codeOf(t.card)]);
    const i = backIndex(msg, p, tributeResult, (n) => Math.floor(random() * n));
    return options[i >= 0 ? i : 0];
  };
  return { play, tributeChoice, returnChoice, server };
}

// "belief=models/match/belief.json,worlds=16,candidates=2"; the network comes
// from the benchmark cache (ml/export_danzero.py is not needed: the server
// reads DanZero's checkpoint itself).
export function dzSearchFromSpec(spec, readJson) {
  const o = {};
  for (const part of spec.split(",").filter(Boolean)) {
    const [k, v] = part.split("=");
    if (v === undefined) throw Error(`dzsearch option without a value: ${part}`);
    o[k] = ["belief", "sampler", "model"].includes(k) ? v : Number(v);
    if (Number.isNaN(o[k])) throw Error(`${k} needs a number, not ${v}`);
  }
  const { belief, model = ".cache/benchmark/Danzero_plus/wintest/danzero/q_network.ckpt", ...rest } = o;
  for (const k of Object.keys(rest)) if (!(k in DEFAULT_DZSEARCH)) throw Error(`Unknown dzsearch option ${k}`);
  const server = startDzServer({ model });
  const search = makeDzSearch(server, belief ? loadBelief(readJson(belief)) : null, rest);
  return { ...search, server };
}
