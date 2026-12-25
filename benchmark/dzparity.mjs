// Checks the Node port of DanZero (agents/danzero.mjs) against the Python
// client on traces written by benchmark/bothost.py with BOTHOST_TRACE set:
// for every decision of the network, the state rebuilt from the seat's
// messages must equal the client's x_no_action; the network's values and
// choice over the platform's action list must agree; our engine's legal
// actions (agents/danzero.mjs legalActions, which the search plays) must
// hold exactly the platform's card sets; and the network's choice over them
// must be the client's cards. Tribute choices and the returns where the
// client does not draw at random must agree too.
//
//   node benchmark/dzparity.mjs <trace.jsonl> ...
//
// Prints one summary line per file and exits with status 1 on any mismatch
// in the state or the choice.

import { readFileSync } from "node:fs";
import { SeatState } from "./seat.mjs";
import { seeded } from "../game/ai/arena.mjs";
import {
  DZ_STATE_DIM,
  actionFeatures,
  backIndex,
  card2array,
  dzValues,
  legalActions,
  loadDanZero,
  platformNums,
  stateFeatures,
  tributeIndex,
} from "../agents/danzero.mjs";
import { codeOf } from "./wire.mjs";

const setKey = (codes) => codes.slice().sort().join(",");

const net = loadDanZero(JSON.parse(readFileSync(".cache/benchmark/danzero-net.json", "utf8")));
let bad = 0;
for (const file of process.argv.slice(2)) {
  const lines = readFileSync(file, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const state = new SeatState();
  const fill = seeded(1);
  const stats = { unreadPlays: 0, countMismatches: 0 };
  let decisions = 0,
    stateBad = 0,
    choiceBad = 0,
    nearTies = 0,
    maxDiff = 0,
    listBad = 0,
    engineChoiceBad = 0;
  const cardDecisions = { tribute: [0, 0], back: [0, 0, 0] }; // [checked, differ(, random)]
  let tributeResult = [];
  let announced = [];
  for (let i = 0; i < lines.length; i++) {
    const msg = lines[i].message;
    if (!msg) continue;
    state.observe(msg);
    if (msg.type === "notify" && msg.stage === "tribute") tributeResult = msg.result;
    if (msg.type === "notify" && msg.stage === "beginning") announced = [];
    if (msg.type === "notify" && msg.stage === "play") announced.push({ pos: msg.curPos, nums: platformNums(msg.curAction) });
    if (msg.type === "act" && (msg.stage === "tribute" || msg.stage === "back")) {
      // The client's card appears in the next notice of that stage.
      const note = lines.slice(i + 1).find((l) => l.message?.type === "notify" && l.message.stage === msg.stage)?.message;
      const given = note?.result.find((r) => r[0] === state.myPos)?.[2];
      let random = false;
      const ix =
        msg.stage === "tribute"
          ? tributeIndex(msg)
          : backIndex(msg, state.myPos, tributeResult, (n) => ((random = true), 0));
      const c = cardDecisions[msg.stage];
      // A return the client draws at random cannot be checked, whether or not
      // our own draw happens to give the same card.
      if (random) c[2]++;
      else {
        c[0]++;
        if (msg.actionList[ix]?.[2][0] !== given) c[1]++;
      }
      continue;
    }
    if (msg.type !== "act" || msg.stage !== "play" || msg.actionList.length <= 1) continue;
    const d = lines[i + 1]?.decision;
    if (!d) throw Error(`${file}: no decision after line ${i}`);
    decisions++;
    const g = state.game(msg, fill, stats);
    g.dzEvents = announced.slice();
    const s = stateFeatures(g, state.myPos);
    let same = true;
    for (let k = 0; k < DZ_STATE_DIM; k++) if (s[k] !== d.x[k]) same = false;
    if (!same) {
      stateBad++;
      if (stateBad <= 3) {
        const diff = [];
        for (let k = 0; k < DZ_STATE_DIM; k++) if (s[k] !== d.x[k]) diff.push([k, s[k], d.x[k]]);
        console.log(file, "decision", decisions, "state differs at", JSON.stringify(diff.slice(0, 12)));
      }
    }
    const acts = msg.actionList.map((a) => card2array(platformNums(a)));
    const v = dzValues(net, s, acts);
    let best = 0;
    for (let k = 1; k < v.length; k++) if (v[k] > v[best]) best = k;
    for (let k = 0; k < v.length; k++) maxDiff = Math.max(maxDiff, Math.abs(v[k] - d.values[k]));
    // Our engine's list, as the search plays it.
    const ours = legalActions(g, state.myPos);
    const oset = new Set(ours.map((m) => (m ? setKey(m.cards.map(codeOf)) : "PASS")));
    const pset = new Set(msg.actionList.map((a) => (a[0] === "PASS" ? "PASS" : setKey(a[2]))));
    if (oset.size !== pset.size || [...pset].some((k) => !oset.has(k))) listBad++;
    const ov = dzValues(net, s, ours.map(actionFeatures));
    let ob = 0;
    for (let k = 1; k < ov.length; k++) if (ov[k] > ov[ob]) ob = k;
    const real = msg.actionList[d.choice];
    if ((ours[ob] ? setKey(ours[ob].cards.map(codeOf)) : "PASS") !== (real[0] === "PASS" ? "PASS" : setKey(real[2])))
      engineChoiceBad++;
    if (best !== d.choice) {
      const sortedPy = [...d.values].sort((a, b) => b - a);
      if (sortedPy[0] - sortedPy[1] < 1e-5) nearTies++;
      else choiceBad++;
    }
  }
  if (stateBad || choiceBad || listBad || engineChoiceBad || cardDecisions.tribute[1] || cardDecisions.back[1]) bad++;
  console.log(`${file}: ${decisions} decisions, state differs ${stateBad}, choice differs ${choiceBad} (+${nearTies} near ties), largest value difference ${maxDiff.toExponential(2)}; our legal card sets differ ${listBad}, our choice differs ${engineChoiceBad}; tribute ${cardDecisions.tribute[0]} checked, ${cardDecisions.tribute[1]} differ; return ${cardDecisions.back[0]} checked, ${cardDecisions.back[1]} differ (+${cardDecisions.back[2]} drawn at random by the client, not checked)`);
}
process.exit(bad ? 1 : 0);
