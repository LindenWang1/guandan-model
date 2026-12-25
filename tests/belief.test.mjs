import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { chooseAI, strength, wild } from "../fast/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import {
  BELIEF_DIM,
  KINDS,
  OUTCOMES,
  PAIRS,
  beliefLabels,
  beliefLogits,
  beliefProbs,
  beliefState,
  constraints,
  kindOf,
  loadBelief,
  passEvents,
  relative,
  resisters,
  sampleLearned,
  sampleUniform,
  splitIndex,
  tributeHoldings,
} from "../agents/belief.mjs";
import { RECORD_BYTES, generate } from "../agents/beliefgen.mjs";
import { playMatch } from "../agents/matchplay.mjs";
import { evaluate, evaluateJobs } from "../agents/matcheval.mjs";
import { makeNetSearch, netRanking } from "../agents/netsearch.mjs";
import { gatedBest, positionSeed } from "../agents/simulate.mjs";
import { candidates } from "../agents/neural.mjs";
import { loadNet2, makeAgent2 } from "../agents/neural2.mjs";
import { defaultReturnChoice } from "../rules/competition.mjs";

const PPO2 = "models/match/ppo2.json";
const net = loadNet2(JSON.parse(readFileSync(PPO2, "utf8")));

// A small random hand-guessing model in the format ml/train_belief.py writes.
function randomBelief(seed = 3, hidden = [16]) {
  const r = seeded(seed);
  const b64 = (n) => Buffer.from(Float32Array.from({ length: n }, () => (r() - 0.5) * 0.5).buffer).toString("base64");
  const dims = [BELIEF_DIM, ...hidden, KINDS * OUTCOMES];
  return { belief: 1, dim: BELIEF_DIM, layers: dims.slice(1).map((out, i) => ({ in: dims[i], out, w: b64(out * dims[i]), b: b64(out) })) };
}

const expert = (random) => ({
  play: (g, p) => chooseAI(g, p, "expert", random),
  tributeChoice: (g, p, o) => o[0],
  returnChoice: (g, p, o) => defaultReturnChoice(g, null, o),
});

// Plays matches (the network against itself or Expert) and calls
// visit(game, seat, truePasses) before every play choice; truePasses are the
// passes made so far this hand, as the game saw them.
function walk(seeds, visit) {
  const base = makeAgent2(net),
    random = seeded(11);
  let passes = [];
  const wrap = (inner) => ({
    ...inner,
    play: (g, p) => {
      if (!g.playedCards.length) passes = [];
      visit(g, p, passes);
      const m = inner.play(g, p);
      if (!m) passes.push({ seat: p, holder: g.trick.player, key: g.trick.move.key });
      return m;
    },
  });
  seeds.forEach((seed, i) => playMatch(seed, [wrap(base), wrap(i % 2 ? expert(random) : base)], { maxHands: 6 }));
}

const passKey = (e) => `${e.seat}:${e.holder}:${e.key ?? e.move.key}`;

test("passes rebuilt from the plays match the passes made", () => {
  let n = 0;
  walk([940000, 940001, 940002], (g, p, truth) => {
    assert.deepEqual(passEvents(g).map(passKey).sort(), truth.map(passKey).sort());
    n++;
  });
  assert.ok(n > 300);
});

test("state and labels agree on the hidden cards", () => {
  walk([940010, 940011], (g, p) => {
    const s = beliefState(g, p),
      lab = beliefLabels(g, p);
    assert.equal(s.length, BELIEF_DIM);
    assert.ok(s.every((x) => x >= 0 && x <= 1));
    for (let k = 0; k < KINDS; k++) {
      const u = Math.round(s[KINDS + k] * 2);
      if (u === 0) assert.equal(lab[k], 255);
      else assert.ok(lab[k] < (u === 1 ? 3 : 6));
    }
    // The labels describe the real hands.
    relative(p).forEach((q, i) => {
      for (const c of g.hands[q]) {
        const split = lab[kindOf(c)];
        assert.ok(split < 3 ? split === i : PAIRS[split].includes(i));
      }
    });
  });
  assert.equal(splitIndex([2, 0]), 4);
  assert.equal(splitIndex([1]), 1);
});

test("sampled deals keep every public fact", () => {
  const random = seeded(5),
    model = loadBelief(randomBelief());
  let resisted = 0;
  walk([940020, 940021, 940022, 940023], (g, p) => {
    const cons = constraints(g, p),
      held = tributeHoldings(g),
      res = resisters(g);
    if (res.length) resisted++;
    // The real deal itself must keep them.
    for (const q of relative(p))
      for (let k = 0; k < KINDS; k++) assert.ok(g.hands[q].filter((c) => kindOf(c) === k).length >= held[q][k]);
    const probs = beliefProbs(model, g, p);
    for (const hands of [sampleUniform(g, p, random, cons), sampleLearned(g, p, probs, random, cons)]) {
      assert.equal(hands[p], g.hands[p]);
      const hidden = new Set(cons.byKind.flat().map((c) => c.id)),
        seen = new Set();
      for (const q of relative(p)) {
        assert.equal(hands[q].length, g.hands[q].length);
        for (const c of hands[q]) {
          assert.ok(hidden.has(c.id) && !seen.has(c.id));
          seen.add(c.id);
        }
        for (let k = 0; k < KINDS; k++) assert.ok(hands[q].filter((c) => kindOf(c) === k).length >= held[q][k]);
        if (res.length && !res.includes(q)) assert.ok(!hands[q].some((c) => c.r === 16));
      }
      assert.equal(seen.size, hidden.size);
    }
  });
  assert.ok(resisted > 0, "the walk should include a resisted tribute");
});

test("with tributeTop no payer is dealt a card above its tribute, nor a Big Joker", () => {
  const random = seeded(6),
    model = loadBelief(randomBelief());
  let checked = 0;
  walk([940020, 940021, 940022, 940023], (g, p) => {
    const cons = constraints(g, p, { tributeTop: true }),
      held = tributeHoldings(g),
      deals = [g.hands, sampleUniform(g, p, random, cons), sampleLearned(g, p, beliefProbs(model, g, p), random, cons)];
    for (const t of g.tributes.filter((t) => t.kind === "pay" && t.from !== p))
      for (const hands of deals) {
        const n = new Array(KINDS).fill(0);
        for (const c of hands[t.from])
          if (c.r === 16 || (!wild(c, g.level) && strength(c.r, g.level) > strength(t.card.r, g.level))) n[kindOf(c)]++;
        assert.ok(n.every((x, k) => x <= held[t.from][k]));
        checked++;
      }
  });
  assert.ok(checked > 200);
});

test("the learned sampler follows the model's guess", () => {
  let hits = 0,
    draws = 0;
  walk([940040, 940041], (g, p) => {
    const cons = constraints(g, p),
      k = cons.byKind.findIndex((cards, i) => cards.length === 1 && cons.allowed[i].every(Boolean) && !cons.forced[i].some(Boolean));
    if (k < 0 || cons.room.some((r) => r < 3)) return;
    const probs = Array.from({ length: KINDS }, (_, i) => new Array(cons.byKind[i].length === 2 ? 6 : 3).fill(1));
    probs[k] = [1e-6, 1, 1e-6]; // the next player most likely holds it; by chance, a third of the time
    const random = seeded(draws);
    for (let i = 0; i < 10; i++) hits += sampleLearned(g, p, probs, random, cons)[cons.rel[1]].some((c) => kindOf(c) === k);
    draws += 10;
  });
  // 86% here: its hand can be full before the card is dealt.
  assert.ok(draws > 2000 && hits / draws > 0.8, `${hits} of ${draws}`);
});

test("the gate keeps the pick unless another candidate is clearly ahead", () => {
  const gate = { margin: 0, z: 1 };
  assert.equal(gatedBest([[0, 0, 0, 0], [1, 1, 1, 0]], 4, gate), 1); // mean 0.75, se 0.25
  assert.equal(gatedBest([[0, 0, 0, 0], [1, -1, 1, 0]], 4, gate), 0); // mean 0.25, se 0.48
  assert.equal(gatedBest([[0, 0, 0, 0], [-1, -1, -1, 0]], 4, gate), 0); // clearly worse
  assert.equal(gatedBest([[0, 0], [1, 1], [3, 3]], 2, gate), 2); // the best of several
  assert.equal(gatedBest([[0, 0, 0, 0], [1, 1, 1, 0]], 4, { margin: 0.8, z: 1 }), 0);
  // One deal differs: mean = se exactly, which strict always counts as a tie.
  for (let W = 2; W <= 64; W++)
    assert.equal(gatedBest([new Array(W).fill(0), [2 / 3, ...new Array(W - 1).fill(0)]], W, { ...gate, strict: true }), 0);
});

test("the uniform sampler gives each seat its share of a hidden card", () => {
  let checked = 0;
  walk([940030], (g, p) => {
    if (checked || g.playedCards.length < 10 || resisters(g).length) return;
    const cons = constraints(g, p),
      k = cons.byKind.findIndex((cards, i) => cards.length === 1 && cons.forced[i].every((x) => x === 0));
    if (k < 0) return;
    const room = cons.room.map((r, i) => r - cons.forced.reduce((t, f) => t + f[i], 0)),
      total = room.reduce((a, b) => a + b, 0),
      count = [0, 0, 0],
      random = seeded(9),
      N = 6000;
    for (let n = 0; n < N; n++) {
      const hands = sampleUniform(g, p, random, cons);
      relative(p).forEach((q, i) => {
        if (hands[q].some((c) => kindOf(c) === k)) count[i]++;
      });
    }
    room.forEach((r, i) => {
      const expected = r / total,
        se = Math.sqrt((expected * (1 - expected)) / N);
      assert.ok(Math.abs(count[i] / N - expected) < 4 * se, `seat ${i}: ${count[i] / N} vs ${expected}`);
    });
    checked++;
  });
  assert.equal(checked, 1);
});

test("a learned model loads and its probabilities are valid", () => {
  const model = loadBelief(randomBelief());
  walk([940040], (g, p) => {
    const probs = beliefProbs(model, g, p),
      s = beliefState(g, p);
    assert.equal(beliefLogits(model, s).length, KINDS * OUTCOMES);
    probs.forEach((row, k) => {
      const u = Math.round(s[KINDS + k] * 2),
        total = row.reduce((a, b) => a + b, 0);
      if (u === 0) assert.equal(total, 0);
      else assert.ok(Math.abs(total - 1) < 1e-9);
      if (u === 1) assert.ok(row.slice(3).every((x) => x === 0));
    });
  });
  assert.throws(() => loadBelief({ ...randomBelief(), dim: 5 }));
});

test("training records have the stated size and reproduce from their seed", () => {
  const a = generate({ weights: PPO2, first: 940050, matches: 2, rate: 0.2 }),
    b = generate({ weights: PPO2, first: 940050, matches: 2, rate: 0.2 });
  assert.equal(a.data.length % RECORD_BYTES, 0);
  assert.equal(a.data.length / RECORD_BYTES, a.summary.records);
  assert.ok(a.summary.records > 0);
  assert.ok(a.data.equals(b.data));
});

test("search with one candidate plays exactly as the network", () => {
  const base = makeAgent2(net),
    one = makeNetSearch(net, null, { sampler: "uniform", candidates: 1, pass: 0 });
  let n = 0;
  walk([940060, 940061], (g, p) => {
    const a = base.play(g, p),
      b = one.play(g, p);
    if (a === null) assert.equal(b, null);
    else assert.equal(b.key + b.cards.map((c) => c.id), a.key + a.cards.map((c) => c.id));
    n++;
  });
  assert.ok(n > 200);
  assert.equal(one.stats.searched, 0);
});

test("the network's ranking starts with its own pick", () => {
  const base = makeAgent2(net);
  walk([940070], (g, p) => {
    const options = candidates(g, p);
    if (options.length < 2 || (g.trick && g.trick.player % 2 === p % 2)) return;
    const ranked = netRanking(net, g, p, options),
      pick = base.play(g, p);
    const key = (m) => (m ? m.key + m.cards.map((c) => c.id) : "pass");
    assert.equal(ranked.length, options.length);
    assert.equal(key(ranked[0]), key(pick));
  });
});

test("search never reads the real hidden hands and repeats itself", () => {
  const random = seeded(21);
  const agent = () => makeNetSearch(net, null, { sampler: "uniform", budget: 60, minWorlds: 2, maxCards: 12 });
  let compared = 0;
  walk([940080, 940081], (g, p) => {
    if (compared >= 12 || g.hands[p].length > 12 || candidates(g, p).length < 2) return;
    if (g.trick && g.trick.player % 2 === p % 2) return;
    const first = agent().play(g, p),
      again = agent().play(g, p);
    // The same position with the hidden cards dealt differently among the
    // other seats (every public fact kept) must get the same move.
    const other = Object.create(Object.getPrototypeOf(g));
    Object.assign(other, g);
    other.hands = sampleUniform(g, p, random);
    const moved = agent().play(other, p);
    const key = (m) => (m ? m.key + m.cards.map((c) => c.id) : "pass");
    assert.equal(key(again), key(first));
    assert.equal(key(moved), key(first));
    assert.equal(positionSeed(other, p), positionSeed(g, p));
    compared++;
  });
  assert.equal(compared, 12);
});

test("an evaluation split over processes equals one process", async () => {
  const spec = "netsearch:weights=models/match/ppo2.json,sampler=uniform,budget=40,minWorlds=2,maxCards=8";
  const one = evaluate(spec, "neural2:models/match/ppo2.json", { matches: 2, first: 940090, maxHands: 3 });
  const two = await evaluateJobs(spec, "neural2:models/match/ppo2.json", { matches: 2, first: 940090, maxHands: 3, jobs: 2 });
  assert.deepEqual(two.rows, one.rows);
  assert.deepEqual(two.summary, one.summary);
  for (const k of ["decisions", "searched", "switched", "worlds", "steps"]) assert.equal(two.stats.a[k], one.stats.a[k]);
});
