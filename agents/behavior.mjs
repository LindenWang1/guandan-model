// How an agent plays, measured on the same positions for every agent.
//
//   node agents/behavior.mjs hard neural:models/selfplay.json --deals 100
//
// Expert plays every seat of deals 200001.. (the learning-curve deals, never
// the final-evaluation deals). At each position with a real choice, every agent
// named on the command line is asked what it would play, and the answers are
// compared with Expert's:
//   agree        share of choices identical to Expert's
//   beatPartner  share of positions where the partner is winning the trick
//                and the agent plays over it instead of passing
//   pass         share of following positions where the agent passes
//   bombFollow   share of following positions where the agent plays a bomb
//   bombLead     share of leads that are bombs
// Writes JSON to --out (default: stdout only). With --by-deal 1 it also lists
// every deal's counts, for intervals that resample deals
// (ml/analysis_phase5.py).

import { writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { Game, chooseAI } from "../game/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { candidates } from "./neural.mjs";
import { makeAgent } from "./tournament.mjs";

const keyOf = (m) =>
  m
    ? m.key +
      "|" +
      m.cards
        .map((c) => c.id)
        .sort()
        .join()
    : "pass";
const isBomb = (m) => !!m && /bomb|Straight flush/i.test(m.type ?? m.key ?? "");

const COUNTS = [
  "n",
  "agree",
  "partnerTrick",
  "beatPartner",
  "follow",
  "pass",
  "bombFollow",
  "lead",
  "bombLead",
];
const zeros = () => Object.fromEntries(COUNTS.map((k) => [k, 0]));

export function behavior(
  specs,
  { deals = 100, first = 200001, byDeal = false } = {},
) {
  const tally = Object.fromEntries(specs.map((s) => [s, zeros()]));
  const perDeal = [];
  for (let deal = first; deal < first + deals; deal++) {
    const counts = Object.fromEntries(specs.map((s) => [s, zeros()]));
    const agents = Object.fromEntries(
      specs.map((s) => [s, makeAgent(s, deal)]),
    );
    const aiRandom = seeded(deal ^ 0x9e3779b9);
    const g = new Game({ random: seeded(deal), manualTribute: true });
    g.levels = [2, 2];
    g.deal();
    let steps = 0;
    while (g.phase === "playing" && steps++ < 3000) {
      const p = g.turn,
        expert = chooseAI(g, p, "expert");
      if (candidates(g, p).length > 1) {
        const partnerWinning = !!g.trick && g.trick.player % 2 === p % 2;
        for (const s of specs) {
          const ai = agents[s],
            m =
              typeof ai === "function"
                ? ai(g, p)
                : chooseAI(g, p, ai, aiRandom),
            t = counts[s];
          t.n++;
          if (keyOf(m) === keyOf(expert)) t.agree++;
          if (partnerWinning) {
            t.partnerTrick++;
            if (m) t.beatPartner++;
          }
          if (g.trick) {
            t.follow++;
            if (!m) t.pass++;
            if (isBomb(m)) t.bombFollow++;
          } else {
            t.lead++;
            if (isBomb(m)) t.bombLead++;
          }
        }
      }
      if (expert)
        g.play(
          p,
          expert.cards.map((c) => c.id),
          expert.key,
        );
      else g.pass(p);
    }
    for (const s of specs)
      for (const k of COUNTS) tally[s][k] += counts[s][k];
    if (byDeal) perDeal.push({ deal, counts });
  }
  const summary = Object.fromEntries(
    Object.entries(tally).map(([s, t]) => [
      s,
      {
        positions: t.n,
        agree: t.agree / t.n,
        beatPartner: t.beatPartner / t.partnerTrick,
        pass: t.pass / t.follow,
        bombFollow: t.bombFollow / t.follow,
        bombLead: t.bombLead / t.lead,
      },
    ]),
  );
  return byDeal ? { summary, deals: perDeal } : summary;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const specs = [],
    opt = {};
  const v = process.argv.slice(2);
  for (let i = 0; i < v.length; i++)
    if (v[i].startsWith("--")) opt[v[i].slice(2)] = v[++i];
    else specs.push(v[i]);
  const res = behavior(specs, {
    deals: Number(opt.deals ?? 100),
    first: Number(opt.first ?? 200001),
    byDeal: opt["by-deal"] === "1",
  });
  console.log(JSON.stringify(res, null, 2));
  if (opt.out) writeFileSync(opt.out, JSON.stringify(res, null, 2) + "\n");
}
