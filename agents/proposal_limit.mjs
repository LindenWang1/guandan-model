// How much does choosing among a proposal network's best k moves cost?
//
//   node agents/proposal_limit.mjs --k 2 [--matches 100] [--first 994000000]
//        [--proposal models/match/dmc.json] [--out results/proposal-limit/k2.json]
//
// The PPO networks choose among the top_k moves of a fixed DMC network
// (ml/train_ppo.py). This asks what a much stronger judge could do under that
// limit: DanZero's published network plays, but only among the proposal's k
// best moves (and with our pass rule), against DanZero without any limit.
// --k 0 keeps the rest of what binds our networks: the pass rule, one choice of
// cards per combination, and going out whenever a move does. The tribute return
// is DanZero's own, though our networks' top_k binds it too. Whole matches in our engine
// under the official rules, every deal from both sides.
//
// It is not a hard ceiling: a policy trained under the limit could adapt to it.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { parseArgs } from "node:util";
import { seeded } from "../game/ai/arena.mjs";
import { wilson } from "../benchmark/stats.mjs";
import { actionFeatures, stateFeatures } from "./danzero.mjs";
import { makeDanZeroAgent, startDzServer } from "./dzsearch.mjs";
import { STATE_DIM, encodeAction2, encodeState2 } from "./features2.mjs";
import { playMatch } from "./matchplay.mjs";
import { candidates, qValuesBatch } from "./neural.mjs";
import { loadNet2, topIndices } from "./neural2.mjs";

const { values: o } = parseArgs({
  options: {
    k: { type: "string", default: "2" },
    matches: { type: "string", default: "100" },
    first: { type: "string", default: "994000000" },
    proposal: { type: "string", default: "models/match/dmc.json" },
    model: { type: "string", default: ".cache/benchmark/Danzero_plus/wintest/danzero/q_network.ckpt" },
    out: { type: "string" },
  },
});
const k = Number(o.k) || Infinity;
const proposal = loadNet2(JSON.parse(readFileSync(o.proposal, "utf8")));
const s = new Float32Array(STATE_DIM);
const server = startDzServer({ model: o.model });
const danzero = makeDanZeroAgent(server, seeded(5));

const limited = {
  ...danzero,
  play: (g, p) => {
    let options = candidates(g, p);
    if (options.length <= 1) return options[0] ?? null;
    if (g.trick && g.trick.player % 2 === p % 2) return null; // the networks' pass rule
    if (options.length > k) {
      encodeState2(g, p, s);
      const q = qValuesBatch(proposal, s, options.map((m) => encodeAction2(g, p, m)));
      options = topIndices(q, k).map((i) => options[i]);
    }
    const [v] = server.values([{ state: stateFeatures(g, p), actions: options.map(actionFeatures) }]);
    let best = 0;
    for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
    return options[best];
  },
};

const rows = [],
  aiRandom = seeded(3);
for (let i = 0; i < Number(o.matches); i++)
  for (const team of [0, 1]) {
    const r = playMatch(Number(o.first) + i, team === 0 ? [limited, danzero] : [danzero, limited], { aiRandom });
    rows.push({ seed: Number(o.first) + i, limitedTeam: team, won: r.winner === team, hands: r.hands });
  }
const wins = rows.filter((r) => r.won).length,
  ci = wilson(wins, rows.length);
const summary = { k: Number(o.k) || "all", proposal: o.proposal, matches: rows.length, wins, winRate: ci.rate, ci95: [ci.low, ci.high] };
console.log(JSON.stringify(summary));
if (o.out) {
  mkdirSync(dirname(o.out), { recursive: true });
  writeFileSync(o.out, JSON.stringify({ summary, rows }, null, 1) + "\n");
}
server.close();
process.exit(0);
