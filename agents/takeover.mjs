// When does taking over from a winning partner pay? Measured with rollouts.
//
//   node agents/takeover.mjs --first 700001 --deals 100 --worlds 32 --out t.csv
//
// Expert plays every seat of the given deals (Phase 2 analysis deals,
// 700001.., used for nothing else). At each position where the partner is
// winning the trick and the player could beat it, two moves are compared:
//   pass      what every built-in AI does: let the partner keep the trick;
//   take      take over with the play that leaves the hand able to finish in
//             the fewest more plays (counted by Expert's hand planner; ties
//             go to the play that leaves the better-planned hand).
// The candidate is fixed in advance rather than picked as the best of several
// after the rollouts, so its estimate is not inflated by the winner's curse.
// Each move is played in the same `worlds` sampled deals of the unseen cards
// (as the search agent samples them: matching public card counts, never the
// real cards) and every seat finishes the hand as Expert. The CSV has one row
// per position: the deal, the features of the position, and the mean and
// standard error of (take - pass) in levels per hand for the player's team.

import { writeFileSync } from "node:fs";
import { Game, chooseAI, moves } from "../game/dist/engine.js";
import { unseenCards, _test } from "../game/dist/expert-ai.js";
import { seeded } from "../game/ai/arena.mjs";
import { playsLeft, PLAYS_ONLY } from "./neural.mjs";
import { simulation, sampleHands, playOut } from "./search.mjs";

const { planScore } = _test;
const isBomb = (m) => /bomb|Straight flush/i.test(m.type ?? m.key ?? "");

function play(s, p, m) {
  if (m)
    s.play(
      p,
      m.cards.map((c) => c.id),
      m.key,
    );
  else s.pass(p);
}

// The take-over candidate: fewest plays left, then the better-planned hand.
function takeCandidate(g, p, options) {
  const hand = g.hands[p];
  let best = null,
    bestKey = null;
  for (const m of options) {
    const used = new Set(m.cards.map((c) => c.id));
    const rest = hand.filter((c) => !used.has(c.id));
    const key = [
      rest.length ? planScore(rest, g.level, PLAYS_ONLY) : 0,
      rest.length ? planScore(rest, g.level) : -Infinity,
    ];
    if (!best || key[0] < bestKey[0] || (key[0] === bestKey[0] && key[1] < bestKey[1]))
      [best, bestKey] = [m, key];
  }
  return best;
}

export function takeoverPositions({ first, deals, worlds }) {
  const rows = [];
  for (let deal = first; deal < first + deals; deal++) {
    const g = new Game({ random: seeded(deal), manualTribute: true });
    g.levels = [2, 2];
    g.deal();
    const random = seeded(deal ^ 0x5bd1e995);
    let steps = 0;
    while (g.phase === "playing" && steps++ < 3000) {
      const p = g.turn;
      const expert = chooseAI(g, p, "expert");
      const partner = (p + 2) % 4;
      if (g.trick && g.trick.player === partner) {
        const options = moves(g.hands[p], g.level, g.trick.move);
        if (options.length) {
          const take = takeCandidate(g, p, options);
          const unseen = unseenCards(g, p);
          const team = p % 2;
          let sum = 0,
            sq = 0;
          for (let w = 0; w < worlds; w++) {
            const hands = sampleHands(g, p, unseen, random);
            const seed = Math.floor(random() * 2 ** 31);
            const value = (m) => {
              const s = simulation(g, hands);
              play(s, p, m);
              const r =
                s.phase === "playing"
                  ? playOut(s, "expert", seeded(seed))
                  : s.result;
              return (r.winner === team ? 1 : -1) * r.delta;
            };
            const d = value(take) - value(null);
            sum += d;
            sq += d * d;
          }
          const mean = sum / worlds;
          const sd = Math.sqrt(Math.max(0, sq - worlds * mean * mean) / (worlds - 1));
          const opp = [(p + 1) % 4, (p + 3) % 4].map((q) => g.hands[q].length);
          rows.push({
            deal,
            seat: p,
            cards: g.hands[p].length,
            playsNow: planScore(g.hands[p], g.level, PLAYS_ONLY),
            playsAfter: playsLeft(g, p, take),
            goesOut: take.cards.length === g.hands[p].length ? 1 : 0,
            takeCards: take.cards.length,
            takeBomb: isBomb(take) ? 1 : 0,
            trickCards: g.trick.move.cards.length,
            partnerCards: g.hands[partner].length,
            partnerOut: g.hands[partner].length === 0 ? 1 : 0,
            oppMin: Math.min(...opp),
            oppTotal: opp[0] + opp[1],
            options: options.length,
            gain: +mean.toFixed(4),
            se: +(sd / Math.sqrt(worlds)).toFixed(4),
          });
        }
      }
      play(g, p, expert);
    }
  }
  return rows;
}

if (process.argv[1]?.endsWith("takeover.mjs")) {
  const opt = {};
  const v = process.argv.slice(2);
  for (let i = 0; i < v.length; i += 2) opt[v[i].slice(2)] = v[i + 1];
  const rows = takeoverPositions({
    first: Number(opt.first ?? 700001),
    deals: Number(opt.deals ?? 10),
    worlds: Number(opt.worlds ?? 32),
  });
  const cols = Object.keys(rows[0] ?? { deal: 0 });
  const csv = [cols.join(","), ...rows.map((r) => cols.map((c) => r[c]).join(","))].join("\n") + "\n";
  if (opt.out) writeFileSync(opt.out, csv);
  else process.stdout.write(csv);
}
