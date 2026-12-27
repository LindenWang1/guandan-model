// The compiled rollouts (rollout.c): sampled deals played out by Expert,
// tens of times faster than the same rollouts in JavaScript.
//
// loadRollout() returns one WebAssembly instance with setWeights and setNets
// (how the seats play), setPosition, setHistory, setBelief and setCandidates
// (the position), and pick, infer, plainDeals, search, showDeal, replay, arena
// and harvest (the work), each described below.
// rollout.wasm is built from rollout.c by build.sh.

import { readFileSync } from "node:fs";
import { SUITS } from "../../fast/dist/engine.js";
import { DEFAULT_WEIGHTS } from "../../fast/dist/expert-ai.js";

export const MAX_WORLDS = 4096;
export const MAX_CANDIDATES = 64;
export const MAX_DEALS = 16384; // weighed by infer (4 * MAXW in rollout.c)
const KINDS = 54,
  TYPE = { Single: 0, Pair: 1, Triple: 2, "Full house": 3, Straight: 5, "Straight flush": 6, Tube: 7, Plate: 8, "Four-joker bomb": 9 };
const typeOf = (m) => (m ? (TYPE[m.type] ?? 4) : 255);
const kindOf = (c) => (c.r <= 14 ? (c.r - 2) * 4 + SUITS.indexOf(c.s) : 37 + c.r);
// Terms only the compiled Expert knows (Weights in rollout.c); these values
// switch them off, so the default weights play as Expert does.
export const EXTRA_WEIGHTS = Object.freeze({
  lowSingle: 0, dangerAt: 6, leadBossEarly: 0, passLast: 0, passCards: 0, passPartner: 0,
  followHigh: 0, followBombRest: 0, overPartner: 1e6, overPartnerHeight: 0, overPartnerBomb: 0,
  lowPair: 0, lowTriple: 0, bombSize: 0, ctrlLevel: 0, ctrlSmall: 0, ctrlBig: 0, runStraight: 0, runTube: 0, runPlate: 0,
  leadSingle: 0, leadPair: 0, leadTriple: 0, leadFull: 0, leadStraight: 0, leadTube: 0, leadPlate: 0,
  leadHeightLate: 0, followHeightLate: 0, bombLength: 0, bombHeight: 0, bombTrick: 0, bombPlan: 0,
  passHeight: 0, passNear: 0, passPartnerNear: 0,
  ctrlTop: 0, leadLast: 0, leadLastBoss: 0, leadTwoBoss: 0, followLast: 0, followLastBoss: 0, followTwoBoss: 0,
  passLastPlay: 0, leadNear: 0, followNear: 0,
});
const BASE_WEIGHTS = { ...DEFAULT_WEIGHTS, ...EXTRA_WEIGHTS };
const WEIGHTS = Object.keys(BASE_WEIGHTS);

let compiled;
export function loadRollout() {
  compiled ??= new WebAssembly.Module(readFileSync(new URL("./rollout.wasm", import.meta.url)));
  const x = new WebAssembly.Instance(compiled).exports,
    bytes = (at, n) => new Uint8Array(x.memory.buffer, at, n),
    doubles = (at, n) => new Float64Array(x.memory.buffer, at, n);
  const given = bytes(x.p_given(), 4 * KINDS),
    SIZE = WEIGHTS.length + 1, // and one number the C code sets itself
    weights = doubles(x.p_weights(), 2 * SIZE),
    probs = doubles(x.p_probs(), KINDS * 6),
    hidden = bytes(x.p_hidden(), KINDS),
    forced = bytes(x.p_forced(), KINDS * 3),
    allowed = bytes(x.p_allowed(), KINDS * 3),
    room = bytes(x.p_room(), 3),
    rel = bytes(x.p_rel(), 3),
    cards = bytes(x.p_cand(), MAX_CANDIDATES * KINDS),
    info = bytes(x.p_info(), MAX_CANDIDATES * 4),
    trace = bytes(x.p_trace(), 4096),
    evSeat = bytes(x.p_ev_seat(), 256),
    evTrick = bytes(x.p_ev_trick(), 1024),
    evMove = bytes(x.p_ev_move(), 1024),
    evCards = bytes(x.p_ev_cards(), 256 * KINDS),
    planned = doubles(x.p_planned(), 1024),
    likedIndex = new Int32Array(x.memory.buffer, x.p_liked_index(), 25),
    likedScore = doubles(x.p_liked_score(), 25),
    results = new Int8Array(x.memory.buffer, x.p_results(), MAX_CANDIDATES * MAX_WORLDS);
  let level = 0;
  let sides = [{}, {}], refiners = [null, null]; // as last set below
  const netSize = x.net_size(),
    nets = new Float32Array(x.memory.buffer, x.p_net(), 2 * netSize);
  const k = {
    results,
    // Weights of Expert's scoring for each side in the rollouts.
    setWeights(a = DEFAULT_WEIGHTS, b = a) {
      sides = [a, b];
      WEIGHTS.forEach((n, i) => {
        weights[i] = a[n] ?? BASE_WEIGHTS[n];
        weights[SIZE + i] = b[n] ?? BASE_WEIGHTS[n];
      });
      if (level) x.init(level);
    },
    // Small networks over Expert's choice for each side (rollout.c, Net), as
    // flat arrays from ml/train_refiner.py, or null for none.
    setNets(a = null, b = a) {
      [a, b].forEach((n, i) => {
        if (n && n.length !== netSize) throw Error(`A network of ${n.length} numbers, not ${netSize}`);
        refiners[i] = n;
        n ? nets.set(n, i * netSize) : nets.fill(0, i * netSize, (i + 1) * netSize);
      });
    },
    netSize,
    // Training positions for such a network, as bytes (harvest in rollout.c).
    // Both sides play by the first side's weights and network for it.
    harvest(lv, seed, n, rate) {
      const w = sides, r = refiners;
      k.setWeights(w[0]);
      k.setNets(r[0]);
      level = lv;
      const size = x.harvest(lv, seed, n, rate);
      k.setWeights(...w);
      k.setNets(...r);
      return new Uint8Array(x.memory.buffer, x.p_harvested(), size);
    },
    // hands: the four hands, or null for a hand to be dealt by search().
    setPosition(g, hands) {
      if (g.level !== level) x.init((level = g.level));
      given.fill(0);
      hands.forEach((h, p) => h?.forEach((c) => given[p * KINDS + kindOf(c)]++));
      const t = g.trick, o = g.order;
      x.position(g.turn, typeOf(t?.move), t?.move.value ?? 0, t?.move.bomb ?? 0, t?.player ?? 0, g.passes, o.length, o[0] ?? 0, o[1] ?? 0, o[2] ?? 0);
    },
    // Plays the position to the end; returns team 0's levels and the moves.
    replay() {
      const value = x.replay();
      return { value, moves: Array.from({ length: x.traced() }, (_, i) => [...trace.subarray(4 * i, 4 * i + 4)]) };
    },
    // a's weights (setWeights) against b's on n deals at one level, both sides
    // each: the sum over the deals of a's levels in the two hands, and of its
    // square.
    arena(lv, seed, n) {
      level = lv;
      const sum = x.arena(lv, seed, n);
      return { sum, squares: x.arena_squares() };
    },
    // moves: the choices of the player to move (null is a pass).
    setCandidates(moves) {
      cards.fill(0, 0, moves.length * KINDS);
      moves.forEach((m, i) => {
        m?.cards.forEach((c) => cards[i * KINDS + kindOf(c)]++);
        info.set([typeOf(m), m?.value ?? 0, m?.bomb ?? 0, m?.cards.length ?? 0], 4 * i);
      });
    },
    // cons from constraints() and rows from beliefProbs() (agents/belief.mjs).
    setBelief(cons, rows) {
      for (let i = 0; i < KINDS; i++) {
        hidden[i] = cons.byKind[i].length;
        for (let j = 0; j < 3; j++) {
          forced[3 * i + j] = cons.forced[i][j];
          allowed[3 * i + j] = cons.allowed[i][j] ? 1 : 0;
        }
        for (let j = 0; j < 6; j++) probs[6 * i + j] = rows[i][j];
      }
      room.set(cons.room);
      rel.set(cons.rel);
    },
    // Expert's choice for the player to move, by its weights: an index into
    // moves(), or -1 for a pass, and the plan's score after each move. Call
    // setPosition and setBelief first.
    pick() {
      const index = x.pick();
      // liked: with a network, the choices it scored, best first.
      const liked = Array.from({ length: x.n_liked() }, (_, i) => ({ index: likedIndex[i], score: likedScore[i] })).sort((a, b) => b.score - a.score);
      return { index, planned: planned.subarray(0, x.options()), liked };
    },
    // The plays and passes of the hand so far (events() below), for infer()
    // and for the network. Call it after setPosition. The compiled code has
    // room for 256; of a longer hand (none has been seen) it takes the last.
    setHistory(list) {
      list = list.slice(-evSeat.length);
      evCards.fill(0, 0, list.length * KINDS);
      list.forEach((e, i) => {
        const t = e.trick;
        evSeat[i] = e.player;
        evTrick.set([typeOf(t?.move), t?.move.value ?? 0, t?.move.bomb ?? 0, t?.player ?? 0], 4 * i);
        evMove.set([typeOf(e.move), e.move?.value ?? 0, 0, 0], 4 * i);
        e.move?.cards.forEach((c) => evCards[i * KINDS + kindOf(c)]++);
      });
      x.remember(list.length);
    },
    // Weighs `from` deals by how well they explain the history and keeps
    // `worlds` of them for search(). temperature and epsilon: how loosely the
    // others are taken to follow these weights. least: the fewest deals the
    // weights may be worth. A play counts as explained by its type and ranks:
    // which suits of them it used is not looked at.
    infer(from, worlds, seed, temperature, epsilon, least) {
      x.use_inferred(1);
      return x.infer(from, worlds, seed, temperature, epsilon, least);
    },
    // Deal `w`'s hands by kind (the seats of setBelief's cons.rel).
    showDeal(seed, w) {
      x.show_deal(seed, w);
      return given;
    },
    plainDeals: () => x.use_inferred(0),
    weight: doubles(x.p_weight(), 4 * MAX_WORLDS),
    // Fills results[candidate * MAX_WORLDS + world] for worlds from..to-1 and
    // the candidates in `which` (indices).
    search(from, to, which, seed) {
      let lo = 0, hi = 0;
      for (const c of which) c < 32 ? (lo |= 1 << c) : (hi |= 1 << (c - 32));
      x.search(from, to, lo, hi, seed);
    },
  };
  k.setWeights();
  return k;
}

// The hand's plays and passes in order, each with the trick before it (null
// for a lead). Passes are not recorded by the engine; they follow from the
// order of the plays, as in passEvents() of agents/belief.mjs, with the same
// reading of the one unclear case: a player goes out and the partner plays
// next. It is read as everyone passing and the partner leading, though the
// partner may have played over the finishing play. Expert never does that; the
// tuned and refined Experts do in about 6% of hands (ml/DEEP.md, section 6).
export function events(g) {
  const plays = g.playedCards ?? [],
    last = [-1, -1, -1, -1],
    list = [];
  plays.forEach((e, i) => (last[e.player] = i));
  const order = g.order ?? [],
    outAfter = (s, i) => order.includes(s) && last[s] <= i;
  let trick = null;
  plays.forEach((e, i) => {
    list.push({ player: e.player, move: e.move, trick });
    trick = { player: e.player, move: e.move };
    const next = plays[i + 1]?.player,
      closed = next === undefined ? !g.trick : next === e.player || (outAfter(e.player, i) && next === (e.player + 2) % 4),
      stop = closed ? -1 : (next ?? g.turn);
    for (let k = 1; k <= 3; k++) {
      const s = (e.player + k) % 4;
      if (s === stop) break;
      if (!outAfter(s, i)) list.push({ player: s, move: null, trick });
    }
    if (closed) trick = null;
  });
  return list;
}
export { typeOf };
