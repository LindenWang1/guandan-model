// The compiled rollouts (agents/kernel/rollout.c), the deep search on them
// (agents/deepsearch.mjs) and the match values (agents/matchvalue.mjs).

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import { Game, SUITS, chooseAI } from "../fast/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { constraints, kindOf, loadBelief, beliefProbs, sampleLearned } from "../agents/belief.mjs";
import { makeDeepSearch } from "../agents/deepsearch.mjs";
import { MAX_WORLDS, events, loadRollout, typeOf } from "../agents/kernel/rollout.mjs";
import { after, handValues, winChance } from "../agents/matchvalue.mjs";
import { playMatch } from "../agents/matchplay.mjs";
import { makeMatchAgent } from "../agents/matcheval.mjs";
import { keyOf } from "../agents/simulate.mjs";
import { CompetitionGame, RULESETS } from "../rules/competition.mjs";

const start = (deal) => {
  const g = new Game({ random: seeded(deal), manualTribute: true });
  g.levels = [2 + (deal % 13), 2 + (deal % 13)];
  return g.deal();
};
const play = (g, p, m) => (m ? g.play(p, m.cards.map((c) => c.id), m.key) : g.pass(p));

test("rollout.wasm was built from the committed source", () => {
  const dir = "agents/kernel/",
    lines = readFileSync(`${dir}rollout.sha256`, "utf8").trim().split("\n");
  assert.equal(lines.length, 2);
  for (const line of lines) {
    const [built, file] = line.split(/\s+/);
    assert.equal(createHash("sha256").update(readFileSync(dir + file)).digest("hex"), built, file);
  }
});

test("the compiled Expert plays whole hands move for move as the engine's", () => {
  const k = loadRollout();
  for (let deal = 1; deal <= 60; deal++) {
    const g = start(deal);
    k.setPosition(g, g.hands.map((h) => h.slice()));
    const { value, moves } = k.replay(),
      real = [];
    while (g.phase === "playing") {
      const p = g.turn,
        m = chooseAI(g, p, "expert");
      real.push(m ? [p, typeOf(m), m.value, m.type === "Full house" ? m.ranks[3] : m.suit ? SUITS.indexOf(m.suit) : 0] : [p, 255, 0, 0]);
      play(g, p, m);
    }
    assert.deepEqual(moves, real, `deal ${deal}`);
    assert.equal(value, (g.result.winner === 0 ? 1 : -1) * g.result.delta);
  }
});

test("without search the agent is Expert, card for card", () => {
  const agent = makeDeepSearch({ worlds: 0 });
  for (let deal = 1; deal <= 25; deal++) {
    const g = start(deal);
    while (g.phase === "playing") {
      const p = g.turn,
        m = chooseAI(g, p, "expert");
      assert.equal(keyOf(agent(g, p)), keyOf(m));
      play(g, p, m);
    }
  }
});

test("the agent never reads another seat's cards", () => {
  const read = (f) => JSON.parse(readFileSync(`models/deep/${f}.json`, "utf8")),
    weights = read("weights"),
    set = { weights, worlds: 64, first: 16, deals: 256, least: 64 },
    deep = { ...set, belief: loadBelief(read("belief")) },
    refined = { ...set, belief: loadBelief(read("belief-refined")), net: read("refiner"), candidates: 8 };
  const agents = [deep, refined, { ...refined, worlds: 0 }].map((x) => () => makeDeepSearch(x, seeded(5)));
  // Hands with tribute, from the second hand of up to five matches to its end, so
  // with one and two seats out too. The first with search, the others without.
  const random = seeded(9);
  let after = 0;
  for (let seed = 4; seed <= 8; seed++) {
    const g = new CompetitionGame({ random: seeded(seed) }).deal();
    while (g.phase === "playing") play(g, g.turn, chooseAI(g, g.turn, "expert"));
    if (g.deal().tributes.length === 0) continue;
    after++;
    for (let n = 0; g.phase === "playing"; n++) {
      const p = g.turn,
        others = [0, 1, 2, 3].filter((q) => q !== p),
        pool = others.flatMap((q) => g.hands[q]);
      for (let i = pool.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [pool[i], pool[j]] = [pool[j], pool[i]];
      }
      const other = Object.assign(Object.create(Object.getPrototypeOf(g)), g, { hands: g.hands.slice() });
      let at = 0;
      for (const q of others) other.hands[q] = pool.slice(at, (at += g.hands[q].length));
      const now = after === 1 ? agents : agents.slice(2),
        ms = now.map((agent) => agent()(g, p));
      now.forEach((agent, i) => assert.equal(keyOf(agent()(other, p)), keyOf(ms[i])));
      play(g, p, ms[n % now.length]);
    }
  }
  assert.ok(after >= 3);
});

const refiner = () => JSON.parse(readFileSync("models/deep/refiner.json", "utf8"));
test("the network plays the same on its own and inside the rollouts", () => {
  const weights = JSON.parse(readFileSync("models/deep/weights.json", "utf8")),
    net = refiner(),
    agent = makeDeepSearch({ weights, net, worlds: 0 }),
    k = loadRollout();
  k.setWeights(weights);
  k.setNets(net.net);
  for (let deal = 1; deal <= 40; deal++) {
    const g = start(deal);
    k.setPosition(g, g.hands.map((h) => h.slice()));
    const { moves } = k.replay(),
      real = [];
    while (g.phase === "playing") {
      const p = g.turn,
        m = agent(g, p);
      real.push(m ? [p, typeOf(m), m.value, m.type === "Full house" ? m.ranks[3] : m.suit ? SUITS.indexOf(m.suit) : 0] : [p, 255, 0, 0]);
      play(g, p, m);
    }
    assert.deepEqual(moves, real, `deal ${deal}`);
  }
});

test("a network that adds nothing leaves the engine's Expert as it is", () => {
  // Under the tuned weights it does not quite: with a network every follow is
  // checked for being unbeatable, and choose() skips some of these checks
  // without one (the note on followBoss in rollout.c).
  const k = loadRollout(),
    nothing = new Array(k.netSize).fill(0);
  nothing[0] = nothing[1] = 1; // on, and Expert's score at full weight
  for (let deal = 1; deal <= 20; deal++) {
    const g = start(deal), hands = () => g.hands.map((h) => h.slice());
    k.setNets(null);
    k.setPosition(g, hands());
    const plain = k.replay();
    k.setNets(nothing);
    k.setPosition(g, hands());
    assert.deepEqual(k.replay(), plain, `deal ${deal}`);
  }
});

test("training positions come out the same from the same seed", () => {
  const k = loadRollout();
  k.setNets(refiner().net);
  const a = k.harvest(7, 3, 5, 0.4).slice();
  assert.ok(a.length > 10000);
  assert.deepEqual(k.harvest(7, 3, 5, 0.4).slice(), a);
  // ...whatever the other side had, which it leaves as it was.
  k.setNets(null);
  k.setWeights({}, { lowSingle: 3 });
  const plain = k.arena(5, 1, 300).sum;
  k.setNets(refiner().net, null);
  k.setWeights({}, {});
  assert.deepEqual(k.harvest(7, 3, 5, 0.4).slice(), a);
  k.setWeights({}, { lowSingle: 3 });
  k.setNets(null);
  k.harvest(7, 3, 5, 0.4);
  assert.equal(k.arena(5, 1, 300).sum, plain);
});

test("a file that is no network is refused", () => {
  assert.throws(() => makeDeepSearch({ net: JSON.parse(readFileSync("models/deep/weights.json", "utf8")) }), /Not a network/);
});

test("the compiled sampler deals as sampleLearned does", () => {
  // Compared through what the rollouts see: in the last cards of a hand the
  // result depends on who holds them, so the same distribution of deals gives
  // the same mean result.
  const belief = loadBelief(JSON.parse(readFileSync("models/match/belief.json", "utf8"))),
    k = loadRollout(),
    random = seeded(77);
  let compared = 0;
  for (let deal = 1; deal <= 12; deal++) {
    const g = start(deal);
    while (g.phase === "playing" && g.hands[g.turn].length > 8) play(g, g.turn, chooseAI(g, g.turn, "expert"));
    if (g.phase !== "playing" || !g.trick) continue;
    const p = g.turn,
      cons = constraints(g, p, { tributeTop: true }),
      probs = beliefProbs(belief, g, p),
      N = 3000;
    k.setPosition(g, g.hands.map((h, q) => (q === p ? h : null)));
    k.setCandidates([null]);
    k.setBelief(cons, probs);
    k.search(0, N, [0], deal);
    const mean = (f) => {
      let s = 0, q = 0;
      for (let i = 0; i < N; i++) { const v = f(i); s += v; q += v * v; }
      return [s / N, Math.sqrt((q / N - (s / N) ** 2) / N)];
    };
    const [a, sa] = mean((i) => k.results[i]);
    const team = p % 2;
    const copy = Array.from({ length: N });
    for (let i = 0; i < N; i++) {
      const hands = sampleLearned(g, p, probs, random, cons);
      const s = Object.assign(Object.create(Object.getPrototypeOf(g)), g, { hands });
      k.setPosition(s, hands);
      copy[i] = passed(k, s, p) * (team ? -1 : 1);
    }
    const [b, sb] = mean((i) => copy[i]);
    assert.ok(Math.abs(a - b) <= 4.5 * Math.hypot(sa, sb) + 1e-9, `deal ${deal}: ${a} and ${b}`);
    compared++;
  }
  assert.ok(compared >= 5);
});
// Team 0's levels when seat p passes and the compiled Expert plays on.
function passed(k, s, p) {
  k.setCandidates([null]);
  const cons = { rel: [(p + 2) % 4, (p + 1) % 4, (p + 3) % 4] },
    byKind = Array.from({ length: 54 }, () => []),
    forced = Array.from({ length: 54 }, () => [0, 0, 0]);
  cons.rel.forEach((q, i) => s.hands[q].forEach((c) => { byKind[kindOf(c)].push(c); forced[kindOf(c)][i]++; }));
  k.setBelief({ ...cons, byKind, forced, allowed: forced.map(() => [true, true, true]), room: cons.rel.map((q) => s.hands[q].length) }, forced.map(() => [1, 1, 1, 1, 1, 1]));
  k.search(MAX_WORLDS - 1, MAX_WORLDS, [0], 1);
  return k.results[MAX_WORLDS - 1] * (p % 2 ? -1 : 1);
}

test("events() gives every play and pass with the trick it faced", () => {
  let passes = 0, wrong = 0;
  for (let deal = 1; deal <= 30; deal++) {
    const g = start(deal),
      real = [];
    while (g.phase === "playing") {
      const p = g.turn,
        m = chooseAI(g, p, "expert"),
        t = g.trick;
      if (deal % 3 === 0 || real.length % 7 === 0) {
        const got = events(g);
        assert.equal(got.length, real.length, `deal ${deal}`);
        got.forEach((e, i) => {
          assert.equal(e.player, real[i].player);
          assert.equal(e.move, real[i].move);
          // The one unclear case (a partner of a player who just went out)
          // is read as a new lead, which the engine's Expert always makes true
          // and the tuned one does not (events() in rollout.mjs).
          if (e.trick?.move !== real[i].trick?.move) wrong++;
        });
      }
      real.push({ player: p, move: null, trick: t && { player: t.player, move: t.move } });
      if (m) real.at(-1).move = g.play(p, m.cards.map((c) => c.id), m.key);
      else { passes++; g.pass(p); }
    }
  }
  assert.ok(passes > 500);
  assert.equal(wrong, 0);
});

test("weighing deals by the plays puts more hidden cards in the right hands", () => {
  const belief = loadBelief(JSON.parse(readFileSync("models/match/belief.json", "utf8"))),
    k = loadRollout(),
    M = 512, LEAST = 64;
  let gain = 0, positions = 0;
  for (let deal = 1; deal <= 24; deal++) {
    const g = start(deal);
    for (let n = 0; n < 30 && g.phase === "playing"; n++) play(g, g.turn, chooseAI(g, g.turn, "expert"));
    if (g.phase !== "playing") continue;
    const p = g.turn,
      cons = constraints(g, p, { tributeTop: true }),
      truth = [0, 1, 2, 3].map(() => new Uint8Array(54));
    g.hands.forEach((h, q) => h.forEach((c) => truth[q][kindOf(c)]++));
    k.setPosition(g, g.hands.map((h, q) => (q === p ? h : null)));
    k.setBelief(cons, beliefProbs(belief, g, p));
    k.setHistory(events(g));
    k.infer(M, 128, deal, 10, 0.1, LEAST);
    let sum = 0, squares = 0, weighed = 0, plain = 0;
    for (let w = 0; w < M; w++) {
      const h = k.showDeal(deal, w), x = k.weight[w];
      let right = 0;
      for (const q of cons.rel) for (let i = 0; i < 54; i++) right += Math.min(h[q * 54 + i], truth[q][i]);
      sum += x; squares += x * x; weighed += x * right; plain += right / M;
    }
    assert.ok((sum * sum) / squares >= LEAST * 0.99, `worth ${(sum * sum) / squares}`);
    gain += (weighed / sum - plain) / cons.room.reduce((a, b) => a + b);
    positions++;
  }
  k.plainDeals();
  assert.ok(gain / positions > 0.02, `gain ${gain / positions}`);
});

test("equal weights are even, and a side's gain is the other's loss", () => {
  const k = loadRollout();
  assert.equal(k.arena(5, 3, 200).sum, 0);
  k.setWeights({ lowSingle: 3 }, {});
  const a = k.arena(9, 3, 400).sum;
  k.setWeights({}, { lowSingle: 3 });
  assert.equal(k.arena(9, 3, 400).sum, -a);
  assert.notEqual(a, 0);
});

test("a hand's match value follows the match rules", () => {
  const rules = RULESETS.openguandan;
  assert.ok(Math.abs(winChance([2, 2], 0, [0, 0], rules) - 0.5) < 1e-6);
  // One side's chance is one minus the other's from the mirrored state.
  assert.ok(Math.abs(winChance([14, 7], 0, [2, 0], rules) + winChance([7, 14], 1, [0, 2], rules) - 1) < 1e-6);
  // Playing A, 1-2 and 1-3 win the match and 1-4 is worth less than 1-3.
  const v = handValues({ rules, levels: [14, 9], declarer: 0, failures: [0, 0] }, 0);
  assert.equal(v[6], 3);
  assert.equal(v[5], 3);
  assert.ok(v[4] < 1);
  // Far from A the values are close to the levels, and without rules equal.
  handValues({ rules, levels: [2, 2], declarer: 0, failures: [0, 0] }, 1).forEach((x, i) => assert.ok(Math.abs(x - (i - 3)) < 0.1));
  assert.deepEqual(handValues({ levels: [2, 2], declarer: 0, failures: [0, 0] }, 0), [-3, -2, -1, 0, 1, 2, 3]);
});

test("the match table moves the levels as the rules engine does", () => {
  for (const ruleset of ["official", "openguandan", "webgame"]) {
    let checked = 0;
    let before = null;
    const seen = (g) => {
      if (before && g.result && g.result !== before.result) {
        const s = after(before.levels, before.declarer, before.failures, g.result.winner, g.result.partnerPlace, g.rules);
        if (g.result.gameWon) assert.equal(s, g.result.winner === 0 ? 1 : 0);
        else if (!g.result.demotion || !g.rules.allAcesDemotion) {
          assert.deepEqual(s.levels, g.levels);
          assert.deepEqual(s.failures, g.failures);
        }
        checked++;
      }
    };
    const agent = makeMatchAgent("deep:worlds=0"),
      watch = { ...agent, play: (g, p) => {
        if (!before || before.game !== g || before.round !== g.round) {
          seen(g);
          before = { game: g, round: g.round, result: g.result, levels: [...g.levels], declarer: g.declarer, failures: [...g.failures] };
        }
        return agent.play(g, p);
      } };
    for (let seed = 1; seed <= 6; seed++) { before = null; playMatch(seed, [watch, watch], { ruleset }); }
    assert.ok(checked > 30);
  }
});
