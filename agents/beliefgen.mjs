// Training data for the hand-guessing model (agents/belief.mjs).
//
//   node agents/beliefgen.mjs --weights models/match/ppo2.json --first 2050000000 \
//        --matches 1500 --rate 0.25 --out data.bin [--mix 0.5] [--agent spec]
//
// --agent puts any agent of agents/matcheval.mjs in the network's place, such
// as the tuned rules (deep:weights=<file>,worlds=0).
//
// Plays whole matches under the official rules. Team 0 is the network; team 1
// is the network too, or with chance --mix Expert or Hard (half each). At a
// share --rate of the network's play choices, it records what that player
// knows (beliefState) and where the hidden cards really are (beliefLabels):
//
//   state   BELIEF_DIM bytes  round(value * 254)
//   labels  KINDS bytes       split index per card kind, 255 if none hidden
//
// Everything follows from --first: match i uses seed first + i for the deals,
// and a stream seeded from it for the opponent, the recording and the
// built-in AI. A summary line of JSON goes to stdout.

import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { chooseAI } from "../fast/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { defaultReturnChoice } from "../rules/competition.mjs";
import { BELIEF_DIM, KINDS, SCALE, beliefLabels, beliefState } from "./belief.mjs";
import { makeMatchAgent } from "./matcheval.mjs";
import { playMatch } from "./matchplay.mjs";
import { loadNet2, makeAgent2 } from "./neural2.mjs";

export const RECORD_BYTES = BELIEF_DIM + KINDS;

export function builtIn(level, random) {
  return {
    play: (g, p) => chooseAI(g, p, level, random),
    tributeChoice: (g, p, options) => options[0],
    returnChoice: (g, p, options) => defaultReturnChoice(g, null, options),
  };
}

export function generate({ weights, first, matches, rate = 0.25, mix = 0.5, agent = null }) {
  const self = agent ? makeMatchAgent(agent) : makeAgent2(loadNet2(JSON.parse(readFileSync(weights, "utf8"))));
  const chunks = [];
  let records = 0,
    hands = 0;
  const opponents = { self: 0, expert: 0, hard: 0 };
  const s = new Float32Array(BELIEF_DIM),
    lab = new Uint8Array(KINDS);
  for (let i = 0; i < matches; i++) {
    const seed = first + i,
      rand = seeded((seed ^ 0x2545f491) >>> 0);
    const kind = rand() < mix ? (rand() < 0.5 ? "expert" : "hard") : "self";
    opponents[kind]++;
    const recorder = {
      ...self,
      play: (g, p) => {
        if (rand() < rate) {
          beliefState(g, p, s);
          beliefLabels(g, p, lab);
          const buf = Buffer.alloc(RECORD_BYTES);
          for (let j = 0; j < BELIEF_DIM; j++) buf[j] = Math.round(s[j] * SCALE);
          buf.set(lab, BELIEF_DIM);
          chunks.push(buf);
          records++;
        }
        return self.play(g, p);
      },
    };
    const other = kind === "self" ? recorder : builtIn(kind, rand);
    const r = playMatch(seed, [recorder, other], { aiRandom: rand });
    hands += r.hands;
  }
  return { data: Buffer.concat(chunks), summary: { matches, hands, records, opponents } };
}

function args() {
  const a = {};
  const v = process.argv.slice(2);
  for (let i = 0; i < v.length; i += 2) a[v[i].replace(/^--/, "")] = v[i + 1];
  return a;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const a = args(),
    t0 = Date.now();
  if (!Number.isInteger(Number(a.first))) throw Error("--first is required");
  const { data, summary } = generate({
    weights: a.weights ?? "models/match/ppo2.json",
    first: Number(a.first),
    matches: Number(a.matches ?? 100),
    rate: Number(a.rate ?? 0.25),
    mix: Number(a.mix ?? 0.5),
    agent: a.agent,
  });
  if (a.out) writeFileSync(a.out, data);
  console.log(JSON.stringify({ ...summary, seconds: (Date.now() - t0) / 1000 }));
}
