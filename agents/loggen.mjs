// Game-log dataset for the analyses in ml/analysis_deals.py.
//
//   node agents/loggen.mjs --hands 10000 --first 500001 --agent expert --out hands.csv
//
// Plays independent hands (fresh game, random level 2..A, no tribute) with one
// agent in all four seats and writes one row per hand: what each team was dealt,
// who led first, how the hand went and how it ended. A second file
// (<out>.moves.csv) lists every play, for move-level analyses.

import { writeFileSync } from "node:fs";
import { Game, chooseAI, wild } from "../game/dist/engine.js";
import { _test } from "../game/dist/expert-ai.js";
import { seeded } from "../game/ai/arena.mjs";
import { levelFor, makeAgent } from "./tournament.mjs";
import { typeIndex, TYPES } from "./features.mjs";

const { planScore } = _test;
// planScore with these weights counts the fewest plays that empty the hand.
const PLAYS_ONLY = { play: 1, bombKeep: 0, control: 0, spareWild: 0 };

function handFeatures(hand, level) {
  const n = new Array(17).fill(0);
  let wilds = 0;
  for (const c of hand) wild(c, level) ? wilds++ : n[c.r]++;
  let bombs = 0,
    bigBombs = 0;
  for (let r = 2; r <= 14; r++)
    if (n[r] >= 4) {
      bombs++;
      if (n[r] >= 6) bigBombs++;
    }
  const fourJokers = n[15] === 2 && n[16] === 2 ? 1 : 0;
  return {
    bombs: bombs + fourJokers,
    bigBombs: bigBombs + fourJokers,
    bigJokers: n[16],
    smallJokers: n[15],
    wilds,
    levelCards: n[level] + wilds,
    aces: level === 14 ? 0 : n[14],
    playsNeeded: planScore(hand, level, PLAYS_ONLY),
  };
}

const opt = {};
const v = process.argv.slice(2);
for (let i = 0; i < v.length; i += 2) opt[v[i].slice(2)] = v[i + 1];
const hands = Number(opt.hands || 1000),
  first = Number(opt.first || 500001),
  agent = opt.agent || "expert",
  out = opt.out || "hands.csv";

const rows = [],
  moveRows = [];
const FEATURES = [
  "bombs",
  "bigBombs",
  "bigJokers",
  "smallJokers",
  "wilds",
  "levelCards",
  "aces",
  "playsNeeded",
];
const t0 = Date.now();
for (let d = first; d < first + hands; d++) {
  const level = levelFor(d, "random");
  const g = new Game({ random: seeded(d), manualTribute: true });
  g.levels = [level, level];
  g.deal();
  const leader = g.turn;
  const seatFeat = g.hands.map((h) => handFeatures(h, level));
  const policy = makeAgent(agent, d),
    aiRandom = seeded(d ^ 0x9e3779b9);
  let moveNo = 0,
    plays = 0,
    tricks = 0;
  const bombsPlayed = [0, 0];
  while (g.phase === "playing") {
    const p = g.turn,
      before = g.trick;
    const m =
      typeof policy === "function"
        ? policy(g, p)
        : chooseAI(g, p, policy, aiRandom);
    if (m) {
      g.play(
        p,
        m.cards.map((c) => c.id),
        m.key,
      );
      if (m.bomb) bombsPlayed[p % 2]++;
      plays++;
      if (!before) tricks++;
      moveRows.push([
        d,
        moveNo,
        p,
        before ? 0 : 1,
        TYPES[typeIndex(m.type)],
        m.cards.length,
        m.bomb,
        g.hands[p].length,
      ]);
    } else g.pass(p);
    moveNo++;
  }
  const r = g.result;
  const row = {
    deal: d,
    level,
    leaderTeam: leader % 2,
    winner: r.winner,
    partnerPlace: r.partnerPlace,
    delta: r.delta,
    turns: moveNo,
    playsMade: plays,
    tricks,
    bombsPlayed0: bombsPlayed[0],
    bombsPlayed1: bombsPlayed[1],
    firstOut: r.order[0],
  };
  for (const f of FEATURES)
    for (const t of [0, 1])
      row[`${f}${t}`] = seatFeat[t][f] + seatFeat[t + 2][f];
  for (const t of [0, 1])
    row[`maxPlaysNeeded${t}`] = Math.max(
      seatFeat[t].playsNeeded,
      seatFeat[t + 2].playsNeeded,
    );
  rows.push(row);
}
const cols = Object.keys(rows[0]);
writeFileSync(
  out,
  [cols.join(","), ...rows.map((r) => cols.map((c) => r[c]).join(","))].join(
    "\n",
  ) + "\n",
);
writeFileSync(
  out.replace(/\.csv$/, "") + ".moves.csv",
  [
    "deal,move,seat,lead,type,cards,bomb,cardsLeft",
    ...moveRows.map((r) => r.join(",")),
  ].join("\n") + "\n",
);
console.log(
  `${hands} hands by ${agent} in ${((Date.now() - t0) / 1000).toFixed(0)} s -> ${out}`,
);
