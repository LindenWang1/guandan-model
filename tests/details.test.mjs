// Small details that a review broke on purpose, one at a time, without any
// earlier test noticing: each test here fails on at least one of those
// changes (sampled deals, the planned return, recorded training values).

import test from "node:test";
import assert from "node:assert/strict";
import { deck, moves, sorted, strength } from "../fast/dist/engine.js";
import { chooseExpert } from "../fast/dist/expert-ai.js";
import { seeded } from "../game/ai/arena.mjs";
import { CompetitionGame } from "../rules/competition.mjs";
import { encodeState2, MATCH_DIM } from "../agents/features2.mjs";
import { STATE_DIM as S1 } from "../agents/features.mjs";
import { BELIEF_DIM, KINDS, OUTCOMES, beliefLogits, constraints, kindOf, loadBelief, sampleUniform } from "../agents/belief.mjs";
import { makeSearch, plannedReturn } from "../agents/search.mjs";
import { simulation } from "../agents/simulate.mjs";

const card = (id) => deck().find((c) => c.id === id);
// Seat 3 paid seat 0 a queen; seat 0 to play with few cards, three each elsewhere.
function position(hands, tributes, turn = 0) {
  const g = new CompetitionGame({ random: seeded(1) });
  g.deal();
  g.phase = "playing"; g.level = 2; g.levels = [2, 2]; g.turn = turn; g.trick = null; g.passes = 0;
  g.hands = hands.map((h) => h.map(card));
  g.tributes = tributes; g.order = [];
  const held = new Set(g.hands.flat().map((c) => c.id));
  g.playedCards = [{ player: 0, move: { type: "x", key: "x", value: 0, bomb: 0, cards: deck().filter((c) => !held.has(c.id)) } }];
  return g;
}

test("features v2: Ace failures, ours then theirs", () => {
  const g = new CompetitionGame({ random: seeded(1), ruleset: "openguandan" }).deal();
  g.failures = [1, 3];
  const at = S1 + 13 + 13 + 1;
  assert.deepEqual([...encodeState2(g, 0).slice(at, at + 2)].map((x) => Math.round(3 * x)), [1, 3]);
  assert.deepEqual([...encodeState2(g, 1).slice(at, at + 2)].map((x) => Math.round(3 * x)), [3, 1]);
});

const pay = [{ kind: "pay", from: 3, to: 0, card: card("0-12-♠") }];
const H = [["0-5-♠", "0-6-♠"], ["0-13-♠", "0-3-♣", "0-4-♦"], ["0-14-♠", "0-3-♦", "0-4-♣"], ["0-12-♦", "0-7-♦", "0-8-♣"]];

test("a payer may hold a card equal to its tribute, and none above", () => {
  const c = constraints(position(H, pay), 0, { tributeTop: true }), i = c.rel.indexOf(3);
  assert.equal(c.allowed[kindOf(card("0-12-♦"))][i], true);
  assert.equal(c.allowed[kindOf(card("0-13-♠"))][i], false);
});

test("sampleUniform with tributeTop is uniform over the deals that keep the facts", () => {
  // Hidden: K and A barred from seat 3; seats 1, 2, 3 have room 3, 1, 3.
  const hands = [["0-5-♠", "0-6-♠"], ["0-13-♠", "0-3-♣", "0-4-♦"], ["0-14-♠"], ["0-12-♦", "0-7-♦", "0-8-♣"]];
  // Two payers give two nested restrictions: seat 3 paid Q, seat 1 paid K.
  const two = [...pay, { kind: "pay", from: 1, to: 2, card: card("1-13-♠") }];
  const g = position(hands, two), random = seeded(9), n = new Map(), N = 20000;
  g.playedCards[0].player = 2; // the kings' other copy is gone
  const cons = constraints(g, 0, { tributeTop: true });
  for (let i = 0; i < N; i++) {
    const h = sampleUniform(g, 0, random, cons);
    const k = [1, 2, 3].map((q) => h[q].map((c) => c.id).sort().join()).join("|");
    n.set(k, (n.get(k) ?? 0) + 1);
  }
  // A must go to seat 2 (its only place), K to seat 1; the other 5 split 2 and 3.
  assert.equal(n.size, 10);
  for (const x of n.values()) assert.ok(Math.abs(x / N - 0.1) < 0.012);
  // One payer: K and A go to seats 1 (room 3) and 2 (room 1) as a random deal puts them.
  const g1 = position(hands, pay), c1 = constraints(g1, 0, { tributeTop: true });
  let both = 0;
  for (let i = 0; i < N; i++) both += sampleUniform(g1, 0, random, c1)[2].every((c) => c.r < 13);
  // P(K, A both in seat 1) = (3/4)(2/3) = 1/2.
  assert.ok(Math.abs(both / N - 0.5) < 0.015, `${both / N}`);
});

// A model that knows nothing but that relative seat 0 (the partner) holds kind k.
function fixedBelief(k) {
  const b = new Float32Array(KINDS * OUTCOMES);
  if (k !== undefined) b[k * OUTCOMES] = 30;
  const b64 = (a) => Buffer.from(a.buffer).toString("base64");
  return loadBelief({ belief: 1, dim: BELIEF_DIM, layers: [{ in: BELIEF_DIM, out: b.length, w: b64(new Float32Array(BELIEF_DIM * b.length)), b: b64(b) }] });
}

// The deals the search really used: the hands seen by a rollout policy.
function dealsUsed(options, g, p) {
  const seen = [];
  class Spy extends CompetitionGame {}
  const s = simulation(g, g.hands);
  Object.setPrototypeOf(s, Spy.prototype);
  const real = CompetitionGame.prototype.pass, play = CompetitionGame.prototype.play;
  Spy.prototype.play = function (...a) { if (this !== s && !this.seen) { this.seen = 1; seen.push(this.hands.map((h) => h.slice())); } return play.apply(this, a); };
  Spy.prototype.pass = function (...a) { if (this !== s && !this.seen) { this.seen = 1; seen.push(this.hands.map((h) => h.slice())); } return real.apply(this, a); };
  makeSearch({ worlds: 60, maxCards: 27, ...options }, seeded(4))(s, p);
  return seen;
}

for (const sampler of ["facts", "learned"])
  test(`the endgame search's "${sampler}" deals keep the tribute fact, in hand order`, () => {
    const g = position(H, pay);
    const deals = dealsUsed({ sampler, belief: fixedBelief() }, g, 0);
    assert.ok(deals.length >= 60);
    for (const h of deals) {
      assert.ok(h[3].every((c) => strength(c.r, 2) <= strength(12, 2)));
      for (const q of [1, 2, 3]) assert.deepEqual(h[q].map((c) => c.id), sorted(h[q], 2).map((c) => c.id));
    }
  });

test("the endgame search's learned deals follow the model", () => {
  const share = (sampler) => {
    const d = dealsUsed({ sampler, belief: fixedBelief(kindOf(card("0-14-♠"))) }, position(H, []), 0);
    return d.filter((h) => h[2].some((c) => c.id === "0-14-♠")).length / d.length;
  };
  assert.ok(share("learned") > 0.6, `${share("learned")}`); // its hand can be full first
  assert.ok(share("facts") < 0.5, `${share("facts")}`); // a third by chance
});

test("returns=planned gives the search the planned return", () => {
  assert.equal(makeSearch({ returns: "planned" }).returnChoice, plannedReturn);
  assert.equal(makeSearch().returnChoice, undefined);
});

test("the planned return prefers to give a weak card when the plan is the same", () => {
  const g = new CompetitionGame(); g.level = 2;
  g.hands = [["0-4-♠", "0-9-♦", "0-13-♠", "1-13-♠"].map(card), [], [], []];
  assert.equal(plannedReturn(g, 0, g.hands[0].filter((c) => c.r <= 10)).id, "0-4-♠");
});

test("the model sees its inputs rounded as the training data stores them", () => {
  const w = new Float32Array(BELIEF_DIM * KINDS * OUTCOMES);
  w[0] = 1;
  const b64 = (a) => Buffer.from(a.buffer).toString("base64");
  const m = loadBelief({ belief: 1, dim: BELIEF_DIM, layers: [{ in: BELIEF_DIM, out: KINDS * OUTCOMES, w: b64(w), b: b64(new Float32Array(KINDS * OUTCOMES)) }] });
  const s = new Float32Array(BELIEF_DIM);
  s[0] = 1 / 27; // 9.407 / 254
  assert.equal(beliefLogits(m, s)[0], Math.fround(9 / 254));
});

test("the planned return is the online bots' choice, on random hands", async () => {
  const { chooseTributeReturn } = await import("../game/dist/expert-ai.js");
  const { returnableCards } = await import("../game/dist/engine.js");
  const random = seeded(12);
  for (let i = 0; i < 60; i++) {
    const g = new CompetitionGame({ random }).deal();
    g.level = 2 + (i % 13);
    const received = g.hands[1][0];
    g.hands[0] = [...g.hands[0], received];
    const options = returnableCards(g.hands[0], received.id);
    assert.equal(plannedReturn(g, 0, options).id, chooseTributeReturn(g.hands[0], received.id, g.level).id);
  }
});

test("a sampled choice is recorded with the log of its softmax probability", async () => {
  const { readFileSync } = await import("node:fs");
  const { loadNet2, makeAgent2 } = await import("../agents/neural2.mjs");
  const { qValuesBatch } = await import("../agents/neural.mjs");
  const { playMatch } = await import("../agents/matchplay.mjs");
  const net = loadNet2(JSON.parse(readFileSync("models/match/ppo2.json", "utf8"))),
    record = [],
    agent = makeAgent2(net, { temperature: 0.1, random: seeded(3), record });
  playMatch(5, [agent, agent], { maxHands: 1 });
  assert.ok(record.length > 20);
  for (const x of record) {
    const e = qValuesBatch(net, x.s, x.acts).map((q) => q / 0.1),
      top = Math.max(...e),
      sum = Math.log(e.reduce((a, q) => a + Math.exp(q - top), 0));
    assert.ok(Math.abs(x.logp - (e[x.pick] - top - sum)) < 1e-9);
  }
});

test("PPO records: several hands without a choice add up, and a draw is 0", async () => {
  const { ppoRecords } = await import("../agents/matchplay.mjs");
  const { STATE_DIM, ACTION_DIM } = await import("../agents/features2.mjs");
  const c = (p) => ({ p, kind: 0, s: new Float32Array(STATE_DIM), acts: [0, 0].map(() => new Float32Array(ACTION_DIM)), pick: 0, logp: 0 });
  const data = ppoRecords([c(0), c(1), c(1), c(1)],
    [{ start: 0, end: 2, value: [1, -1] }, { start: 2, end: 3, value: [0.5, -0.5] }, { start: 3, end: 4, value: [2, -2] }], { winner: null }, 0);
  const size = data.length / 4;
  assert.deepEqual([0, 1, 2, 3].map((k) => data.readFloatLE(k * size + 11)), [3.5, -1, -0.5, -2]);
  assert.deepEqual([0, 1, 2, 3].map((k) => data.readFloatLE(k * size + 15)), [0, 0, 0, 0]);
});

test("tribute and return choices reach the network with their own flag", async () => {
  const { readFileSync } = await import("node:fs");
  const { ACTION_DIM } = await import("../agents/features2.mjs");
  const { loadNet2, makeAgent2 } = await import("../agents/neural2.mjs");
  const record = [], agent = makeAgent2(loadNet2(JSON.parse(readFileSync("models/match/ppo2.json", "utf8"))), { record });
  const g = position(H, []);
  const two = [card("0-5-♠"), card("0-6-♠")];
  agent.tributeChoice(g, 0, two);
  agent.returnChoice(g, 0, two);
  assert.deepEqual(record.map((x) => [x.kind, x.a[ACTION_DIM - 2], x.a[ACTION_DIM - 1]]), [[2, 0, 1], [1, 1, 0]]);
});
