import test from "node:test";
import assert from "node:assert/strict";
import { seeded } from "../game/ai/arena.mjs";
import {
  ACTION_DIM,
  STATE_DIM,
  encodeAction2,
  encodeCardChoice,
  encodeState2,
  knownHoldings,
} from "../agents/features2.mjs";
import { STATE_DIM as STATE1_DIM, encodeState } from "../agents/features.mjs";
import { candidates, qValues, qValuesBatch } from "../agents/neural.mjs";
import { KIND, loadNet2, makeAgent2, topIndices } from "../agents/neural2.mjs";
import { PPO_HEADER_BYTES, SAMPLE_BYTES, handValue, playMatch, runActor } from "../agents/matchplay.mjs";
import { CompetitionGame } from "../rules/competition.mjs";

// A small random network in the JSON format ml/dmc.py writes for version 2.
function randomNet2(seed = 1, hidden = [24, 12]) {
  const r = seeded(seed);
  const b64 = (n) =>
    Buffer.from(Float32Array.from({ length: n }, () => (r() - 0.5) * 0.3).buffer).toString("base64");
  const dims = [STATE_DIM + ACTION_DIM, ...hidden, 1];
  return {
    features: 2,
    state_dim: STATE_DIM,
    action_dim: ACTION_DIM,
    layers: dims.slice(1).map((out, i) => ({ in: dims[i], out, w: b64(out * dims[i]), b: b64(out) })),
  };
}

const inUnit = (v) => v.every((x) => x >= 0 && x <= 1);

// Calls visit(game, seat, kind) before every choice of a match played by a
// random-network agent in all seats.
function walkMatch(seed, ruleset, visit, maxHands = 40) {
  const agent = makeAgent2(loadNet2(randomNet2(seed)), { epsilon: 0.3, random: seeded(seed + 7) });
  const team = {
    play: (g, p) => (visit(g, p, KIND.play), agent.play(g, p)),
    tributeChoice: (g, p, o) => (visit(g, p, KIND.tribute, o), agent.tributeChoice(g, p, o)),
    returnChoice: (g, p, o) => (visit(g, p, KIND.return, o), agent.returnChoice(g, p, o)),
  };
  return playMatch(seed, [team, team], { ruleset, maxHands });
}

test("features v2: fixed sizes, every value in [0, 1], version 1 state first", () => {
  let checked = 0,
    returns = 0;
  for (const ruleset of ["official", "openguandan"])
    walkMatch(3, ruleset, (g, p, kind, options) => {
      if (checked > 4000) return;
      const s = encodeState2(g, p);
      assert.equal(s.length, STATE_DIM);
      assert.ok(inUnit(s));
      checked++;
      if (kind === KIND.play) {
        assert.deepEqual([...s.subarray(0, STATE1_DIM)], [...encodeState(g, p)]);
        for (const m of candidates(g, p)) {
          const a = encodeAction2(g, p, m);
          assert.equal(a.length, ACTION_DIM);
          assert.ok(inUnit(a));
          assert.equal(a[ACTION_DIM - 2] + a[ACTION_DIM - 1], 0);
        }
      } else {
        returns++;
        for (const c of options) {
          const a = encodeCardChoice(g, p, c, kind === KIND.return ? "return" : "tribute");
          assert.ok(inUnit(a));
          assert.equal(a[ACTION_DIM - 2], kind === KIND.return ? 1 : 0);
          assert.equal(a[ACTION_DIM - 1], kind === KIND.tribute ? 1 : 0);
        }
      }
    });
  assert.ok(checked > 1000 && returns > 0, `${checked} states, ${returns} card choices`);
});

test("features v2: the state ignores other players' card faces", () => {
  let checked = 0;
  walkMatch(5, "official", (g, p) => {
    if (checked++ > 1500) return;
    const masked = Object.assign(Object.create(CompetitionGame.prototype), g, {
      hands: g.hands.map((h, j) => (j === p ? h : Array(h.length).fill(null))),
    });
    assert.deepEqual([...encodeState2(g, p)], [...encodeState2(masked, p)]);
  });
  assert.ok(checked > 1000);
});

test("features v2: a return between two other players is not seen", () => {
  const card = (r, s, id) => ({ r, s, id });
  const g = new CompetitionGame();
  Object.assign(g, {
    phase: "playing",
    level: 5,
    levels: [5, 3],
    round: 2,
    hands: [[card(3, "♠", "a")], [card(4, "♠", "b")], [card(6, "♠", "c")], [card(7, "♠", "d")]],
    playedCards: [],
    tributes: [
      { kind: "pay", from: 1, to: 2, card: card(14, "♣", "x") },
      { kind: "return", from: 2, to: 1, card: card(9, "♦", "y") },
    ],
    result: { winner: 0, delta: 2, order: [2, 0, 1, 3], partnerPlace: 2 },
  });
  const other = { ...g.tributes[1], card: card(4, "♦", "z") };
  const g2 = Object.assign(Object.create(CompetitionGame.prototype), g, { tributes: [g.tributes[0], other] });
  // Seat 0 sees the tribute paid to seat 2 but not what seat 2 handed back.
  assert.deepEqual([...encodeState2(g, 0)], [...encodeState2(g2, 0)]);
  assert.deepEqual(knownHoldings(g, 0)[2].map((c) => c.id), ["x"]);
  assert.deepEqual(knownHoldings(g, 0)[1], []);
  // Seat 2 handed the card back, so it knows seat 1 holds it.
  assert.deepEqual(knownHoldings(g, 2)[1].map((c) => c.id), ["y"]);
  assert.notDeepEqual([...encodeState2(g, 2)], [...encodeState2(g2, 2)]);
  // A known card leaves the list once it is played.
  g.playedCards = [{ player: 2, move: { type: "Single", value: 14, bomb: 0, cards: [g.tributes[0].card] } }];
  assert.deepEqual(knownHoldings(g, 0)[2], []);
});

test("matchplay: whole matches are reproducible and their records are consistent", () => {
  const net = randomNet2(9);
  const run = () => runActor({ weights: net, matches: "4", seed: "123", epsilon: "0.1", "max-hands": "60" });
  const a = run(),
    b = run();
  assert.ok(a.data.equals(b.data), "same seeds, same records");
  const { samples, hands, matches } = a.summary;
  assert.equal(matches, 4);
  assert.equal(a.data.length, samples * SAMPLE_BYTES);
  assert.ok(hands >= 4 && samples > hands * 10);
  // Decode: within a match the "after" count never rises and ends at 0; the
  // hand and match results of the two teams are opposite.
  const off = STATE_DIM + ACTION_DIM;
  let prevAfter = Infinity,
    zeros = 0;
  const kinds = [0, 0, 0];
  for (let k = 0; k < samples; k++) {
    const o = k * SAMPLE_BYTES,
      kind = a.data[o + off],
      hand = a.data.readFloatLE(o + off + 1),
      match = a.data.readFloatLE(o + off + 5),
      after = a.data.readUInt16LE(o + off + 9);
    kinds[kind]++;
    // A whole number of levels, at most 15 (a team sent back from A to 2
    // while the other team climbs 3).
    assert.ok(Number.isInteger(Math.round(hand * 3)) && Math.abs(hand * 3 - Math.round(hand * 3)) < 1e-6);
    assert.ok(Math.abs(hand * 3) <= 15);
    assert.ok([-1, 0, 1].includes(match));
    if (after > prevAfter) {
      assert.equal(prevAfter, 0, "a new match starts only after the last hand");
      zeros++;
    }
    prevAfter = after;
  }
  assert.equal(zeros, matches - 1);
  assert.ok(kinds[KIND.play] > 0 && kinds[KIND.return] > 0);
});

test("matchplay: PPO records hold every option and mark each team's ends", () => {
  const net = randomNet2(12);
  const run = () => runActor({ weights: net, matches: "3", seed: "321", temperature: "0.2", "max-hands": "50" });
  const a = run();
  assert.ok(a.data.equals(run().data), "sampling is seeded");
  let o = 0,
    records = 0;
  const lastOfMatch = new Map(),
    handEnds = new Map();
  while (o < a.data.length) {
    const n = a.data.readUInt16LE(o),
      pick = a.data.readUInt16LE(o + 2),
      logp = a.data.readFloatLE(o + 4),
      team = a.data[o + 9],
      ends = a.data[o + 10],
      index = a.data.readUInt32LE(o + 19);
    assert.ok(n >= 2 && pick < n && logp <= 1e-6 && logp > -50);
    const key = `${index}/${team}`;
    if (ends & 2) lastOfMatch.set(key, (lastOfMatch.get(key) ?? 0) + 1);
    if (ends & 1) handEnds.set(key, (handEnds.get(key) ?? 0) + 1);
    o += PPO_HEADER_BYTES + STATE_DIM + n * ACTION_DIM;
    records++;
  }
  assert.equal(o, a.data.length);
  assert.equal(records, a.summary.samples);
  assert.equal(lastOfMatch.size, 6);
  assert.ok([...lastOfMatch.values()].every((c) => c === 1));
  // Each team makes a choice in nearly every hand; the hand-end marks of a
  // match's two teams together cover every hand of it at least once.
  const total = [...handEnds.values()].reduce((x, y) => x + y, 0);
  assert.ok(total >= a.summary.hands && total <= 2 * a.summary.hands);
});

test("makeAgent2: a tiny temperature chooses as the greedy agent does", () => {
  const net = loadNet2(randomNet2(13));
  const greedy = makeAgent2(net),
    cold = makeAgent2(net, { temperature: 1e-6, random: seeded(2) });
  let same = 0,
    n = 0;
  const team = {
    play: (g, p) => {
      const x = greedy.play(g, p),
        y = cold.play(g, p);
      n++;
      if ((x?.key ?? null) === (y?.key ?? null) && (x?.cards ?? []).map((c) => c.id).join() === (y?.cards ?? []).map((c) => c.id).join()) same++;
      return x;
    },
    tributeChoice: greedy.tributeChoice,
    returnChoice: greedy.returnChoice,
  };
  playMatch(31, [team, team], { maxHands: 10 });
  assert.equal(same, n);
});

test("makeAgent2: a proposal network limits the choice to its top options", () => {
  assert.deepEqual(topIndices([0.1, 0.5, 0.5, -1, 0.3], 3), [1, 2, 4]);
  const dmc = randomNet2(21),
    other = randomNet2(22);
  // Proposing one option: the agent plays exactly as the proposal network.
  const one = makeAgent2(loadNet2({ ...other, proposal: dmc, top_k: 1 })),
    plain = makeAgent2(loadNet2(dmc));
  const key = (m) => (m ? `${m.key}:${m.cards.map((c) => c.id).join()}` : "pass");
  let n = 0;
  const team = {
    play: (g, p) => {
      const x = plain.play(g, p);
      assert.equal(key(one.play(g, p)), key(x));
      n++;
      return x;
    },
    tributeChoice: plain.tributeChoice,
    returnChoice: plain.returnChoice,
  };
  playMatch(41, [team, team], { maxHands: 8 });
  assert.ok(n > 100);
  // Proposing two: PPO records hold at most two options.
  const two = { ...other, proposal: dmc, top_k: 2 };
  const { data, summary } = runActor({ weights: two, matches: "2", seed: "9", temperature: "0.2" });
  let o = 0;
  while (o < data.length) {
    const opts = data.readUInt16LE(o);
    assert.equal(opts, 2);
    o += PPO_HEADER_BYTES + STATE_DIM + opts * ACTION_DIM;
  }
  assert.ok(summary.samples > 0);
  assert.throws(() => loadNet2({ ...other, proposal: dmc }), /top_k/);
});

test("makeAgent2: a network saved with partner_pass passes to a winning partner", () => {
  const json = randomNet2(31);
  const plainNet = loadNet2(json),
    passNet = loadNet2({ ...json, partner_pass: true });
  assert.equal(plainNet.partnerPass, false);
  assert.equal(passNet.partnerPass, true);
  const record = [];
  const withRule = makeAgent2(passNet, { record }),
    without = makeAgent2(plainNet);
  const key = (m) => (m ? `${m.key}:${m.cards.map((c) => c.id).join()}` : "pass");
  let forced = 0,
    free = 0;
  const team = {
    play: (g, p) => {
      const before = record.length;
      const x = withRule.play(g, p);
      if (g.trick && g.trick.player % 2 === p % 2 && candidates(g, p).length > 1) {
        // The rule passes, and a pass the rule makes is not a choice.
        assert.equal(x, null);
        assert.equal(record.length, before);
        forced++;
      } else {
        assert.equal(key(x), key(without.play(g, p)));
        free++;
      }
      return x;
    },
    tributeChoice: withRule.tributeChoice,
    returnChoice: withRule.returnChoice,
  };
  playMatch(43, [team, team], { maxHands: 8 });
  assert.ok(forced > 10 && free > 100, `${forced} forced, ${free} free`);
  // The option overrides the network's own setting.
  const off = makeAgent2(passNet, { partnerPass: false });
  let n = 0;
  const offTeam = {
    play: (g, p) => {
      const x = off.play(g, p);
      assert.equal(key(x), key(without.play(g, p)));
      n++;
      return x;
    },
    tributeChoice: off.tributeChoice,
    returnChoice: off.returnChoice,
  };
  playMatch(44, [offTeam, offTeam], { maxHands: 4 });
  assert.ok(n > 50);
});

test("matchplay: a built-in AI can hold one team", () => {
  const net = loadNet2(randomNet2(4));
  const agent = makeAgent2(net);
  const r = playMatch(77, [agent, "hard"], { maxHands: 30, aiRandom: seeded(1) });
  assert.ok(r.hands >= 1 && r.hands <= 30);
  assert.ok([0, 1, null].includes(r.winner));
});

test("loadNet2 accepts only version 2 networks", () => {
  const net = randomNet2(2);
  assert.throws(() => loadNet2({ ...net, features: undefined }), /version 2/);
  assert.throws(() => loadNet2({ ...net, state_dim: STATE1_DIM }), /inputs/);
});

test("qValuesBatch gives exactly the values qValues gives", () => {
  // Widths that are and are not multiples of four, one and three hidden layers.
  for (const hidden of [[24, 12], [13, 6, 5], [9]]) {
    const net = loadNet2(randomNet2(31, hidden));
    let checked = 0;
    walkMatch(31, "official", (g, p, kind, options) => {
      if (kind !== KIND.play || checked >= 60) return;
      const s = encodeState2(g, p),
        acts = candidates(g, p).map((m) => encodeAction2(g, p, m));
      const a = qValues(net, s, acts),
        b = qValuesBatch(net, s, acts);
      assert.equal(b.length, a.length);
      a.forEach((x, i) => assert.ok(Object.is(x, b[i]), `${x} vs ${b[i]}`));
      checked++;
    });
    assert.ok(checked >= 30);
  }
  assert.deepEqual(qValuesBatch(loadNet2(randomNet2(31)), new Float32Array(STATE_DIM), []), []);
});

test("handValue: the change in the team's lead, at every stage of a match", () => {
  const win = (winner, delta, extra = {}) => ({ winner, delta, gameWon: false, ...extra });
  // An ordinary hand: the winners climb 2.
  assert.equal(handValue(win(0, 2), [5, 3], [7, 3], 0), 2 / 3);
  assert.equal(handValue(win(0, 2), [5, 3], [7, 3], 1), -2 / 3);
  // Capped at A: a team on Q (12) that wins 1-2 (3 levels) climbs only 2.
  assert.equal(handValue(win(1, 3), [9, 12], [9, 14], 1), 2 / 3);
  // On A without passing it: nothing changes for either team.
  assert.equal(handValue(win(0, 1), [14, 10], [14, 10], 0), 0);
  // Sent back from A to 2 while the other team climbs 3: a swing of 15.
  assert.equal(handValue(win(1, 3, { demotion: true }), [14, 6], [2, 9], 0), -5);
  // The hand that passes A counts as a climb of its usual size.
  assert.equal(handValue(win(0, 2, { gameWon: true }), [14, 8], [14, 8], 0), 2 / 3);
  assert.equal(handValue(win(0, 2, { gameWon: true }), [14, 8], [14, 8], 1), -2 / 3);
  // Over whole matches the values add up to the final lead (plus the
  // passing climb) and the two teams' values are always opposite.
  const team = makeAgent2(loadNet2(randomNet2(21)), { epsilon: 0.3, random: seeded(4) });
  for (let seed = 50; seed < 56; seed++) {
    let sum = 0,
      last = null;
    const r = playMatch(seed, [team, team], {
      maxHands: 80,
      onHand: (res, _, before, after) => {
        assert.equal(handValue(res, before, after, 0) + handValue(res, before, after, 1), 0);
        sum += handValue(res, before, after, 0);
        last = res;
      },
    });
    const pass = last.gameWon ? (last.winner === 0 ? 1 : -1) * last.delta : 0;
    assert.ok(Math.abs(sum * 3 - (r.levels[0] - r.levels[1] + pass)) < 1e-9, `match ${seed}`);
  }
});
