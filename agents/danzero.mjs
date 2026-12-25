// DanZero's published network as one of our agents.
//
// Translated, with changes, from code of guandan_mcc (Apache License 2.0;
// THIRD_PARTY.md says which functions and what changed).
//
// DanZero (Lu et al., 2022, arXiv 2210.17087) plays through a client
// program (DanZero+'s code, wintest/danzero/client0.py) that follows the
// platform's messages, keeps its own record of the hand, turns it into 567
// numbers per legal action (prepare) and asks the network (model.py: five
// tanh layers of 512 and a linear output) for the action with the highest
// value. This file plays the same network from our engine's state instead,
// so the network can play inside our simulations (agents/dzsearch.mjs) as
// well as at an OpenGuanDan seat (benchmark/seat.mjs, "danzero-port").
//
// The port follows the client line by line:
//
// - events(): the hand's actions in the order the platform announces them:
//   every play, and a pass by every seat still in the hand whose turn it
//   was (none by a seat that has finished). Our engine keeps no passes, so
//   a game carries them in g.dzEvents: the seat records them from the
//   platform's messages, and the search records them in its play-outs
//   (recordPlay). Without g.dzEvents they are rebuilt from the plays and the
//   rules, which is exact until a player finishes: when the winner of a
//   trick has finished, the cards played do not show whether the partner,
//   who leads next, passed first.
// - Tracker: the client's record (action_seq, history_action, remaining,
//   over and the flag that inserts [-1] for a finished player), updated by
//   each event exactly as received_message() updates it.
// - stateFeatures() and actionFeatures(): prepare(), card2array() in the
//   client's column order, and proc_universal().
// - The network: the same layers. Its first layer is split into the part
//   that reads the state (computed once per decision) and the part that
//   reads the action, which gives the same sums in another order.
// - play(): the first action with the largest value. The client sends the
//   only action without asking the network when there is one; so does play().
//   Its actions are the platform's legal actions, which include going out
//   and passing: unlike agents/neural.mjs's candidates(), going out is not
//   forced.
// - tributeIndex() and backIndex(): the client's fixed rules for paying and
//   returning tribute (tribute(), back_action()), on the platform's
//   messages, as the seat receives them. back_action() draws at random in
//   some cases (Python's random.randint); here those draws come from the
//   seat's own seeded stream, so they follow the same rule but not the same
//   draws as a run of the Python client.
//
// The weights are DanZero's own (wintest/danzero/q_network.ckpt), exported
// to JSON by ml/export_danzero.py into the benchmark cache, which git
// ignores: DanZero+'s repository has no license file, so they are read from
// there and never copied into this repository.

import { moves } from "../fast/dist/engine.js";

export const DZ_STATE_DIM = 513;
export const DZ_ACTION_DIM = 54;
const SUIT = { "♥": 0, "♠": 1, "♣": 2, "♦": 3 };

// The client's card number (util.py CardToNum): suit H, S, C, D by 13 ranks
// from 2 to A, then the small joker 52 and the big joker 53.
export function cardNum(c) {
  if (c.r === 15) return 52;
  if (c.r === 16) return 53;
  return SUIT[c.s] * 13 + (c.r - 2);
}

// util.py card2array: counts in a 4 x 13 matrix read column by column (rank
// by rank, the four suits within each rank), then the two jokers. A list that
// is exactly [-1] (a finished player's marker) gives -1 everywhere; other
// -1 entries are skipped.
export function card2array(nums, out = new Float32Array(54), at = 0) {
  if (nums.length === 1 && nums[0] === -1) {
    for (let i = 0; i < 54; i++) out[at + i] = -1;
    return out;
  }
  for (let i = 0; i < 54; i++) out[at + i] = 0;
  for (const n of nums) {
    if (n === -1) continue;
    if (n < 52) out[at + (n % 13) * 4 + Math.floor(n / 13)] += 1;
    else out[at + n] += 1;
  }
  return out;
}

// The hand's actions in the platform's order, from our engine's state:
// [{ pos, nums }], nums [] for a pass, up to the seat whose turn it is.
export function events(g) {
  if (g.dzEvents) return g.dzEvents;
  const ev = [];
  const left = [27, 27, 27, 27];
  const played = g.playedCards;
  let turn = played.length ? played[0].player : g.turn;
  let trick = null,
    passes = 0;
  const doPass = (q) => {
    passes++;
    if (passes === 3) {
      turn = left[trick] ? trick : (trick + 2) % 4;
      trick = null;
      passes = 0;
    } else turn = (q + 1) % 4;
  };
  const skip = () => {
    let guard = 0;
    while (left[turn] === 0 && guard++ < 8) {
      if (trick === null) {
        turn = (turn + 2) % 4;
        break;
      }
      doPass(turn);
    }
  };
  const passUntil = (q) => {
    let guard = 0;
    while (turn !== q) {
      if (trick === null || guard++ > 8) throw Error(`events: no pass leads from seat ${turn} to seat ${q}`);
      ev.push({ pos: turn, nums: [] });
      doPass(turn);
      skip();
    }
  };
  for (const { player, move } of played) {
    passUntil(player);
    ev.push({ pos: player, nums: move.cards.map(cardNum) });
    left[player] -= move.cards.length;
    trick = player;
    passes = 0;
    turn = (player + 1) % 4;
    skip();
  }
  passUntil(g.turn);
  return ev;
}

// The client's record of the hand (client0.py, received_message, stage
// "play"), updated by each announced action.
export class Tracker {
  constructor() {
    this.history = [[], [], [], []];
    this.seq = [];
    this.order = [];
    this.remaining = [27, 27, 27, 27];
    this.over = [];
    // 0 until the client's first own decision, then 1, 2 and 3 as players
    // finish. Every seat decides before anyone can finish, so by the time
    // the flag is read it is at least 1, for every seat alike.
    this.flag = 1;
  }

  push(pos, nums) {
    this.order.push(pos);
    this.seq.push(nums);
    this.history[pos].push(nums);
  }

  observe(just, action) {
    const over = this.over;
    if (over.length === 0) this.push(just, action);
    else if (over.length === 1) {
      const o = over[0];
      if (action.length > 0 && this.flag === 1) {
        this.flag = 2;
        if (just === (o + 3) % 4) {
          this.push(just, action);
          this.push(o, [-1]);
        } else this.push(just, action);
      } else if (this.flag === 1 && (just + 1) % 4 === o) {
        this.flag = 2;
        this.push(just, action);
        this.push(o, [-1]);
        this.push((just + 2) % 4, []);
      } else if (just === (o + 3) % 4 && this.flag === 2) {
        this.push(just, action);
        this.push(o, [-1]);
      } else this.push(just, action);
    } else if (over.length === 2) {
      const nextOut = over.includes((just + 1) % 4);
      if (action.length > 0 && this.flag <= 2) {
        this.flag = 3;
        this.push(just, action);
        if (nextOut) {
          this.push((just + 1) % 4, [-1]);
          this.push((just + 2) % 4, [-1]);
        }
      } else if (this.flag <= 2 && nextOut) {
        this.flag = 3;
        this.push(just, action);
        this.push((just + 1) % 4, [-1]);
        this.push((just + 2) % 4, [-1]);
        if (just === (over[over.length - 1] + 2) % 4) this.push((just + 3) % 4, []);
      } else if (nextOut && this.flag === 3) {
        this.push(just, action);
        this.push((just + 1) % 4, [-1]);
        this.push((just + 2) % 4, [-1]);
      } else this.push(just, action);
    }
    this.remaining[just] -= action.length;
    if (this.remaining[just] === 0) over.push(just);
  }
}

// Plays move m (null: pass) for seat p in game g and records the
// announcement in g.dzEvents.
export function recordPlay(g, p, m) {
  if (m)
    g.play(
      p,
      m.cards.map((c) => c.id),
      m.key,
    );
  else g.pass(p);
  g.dzEvents.push({ pos: p, nums: m ? m.cards.map(cardNum) : [] });
}

export function trackerOf(g) {
  const t = new Tracker();
  for (const e of events(g)) t.observe(e.pos, e.nums);
  return t;
}

// client0.py proc_universal: 12 flags about the wild card (the level's
// heart) and what it could complete, on the hand's card2array (hand).
export function procUniversal(hand, curRank, out = new Float32Array(12), at = 0) {
  for (let i = 0; i < 12; i++) out[at + i] = 0;
  const wildIx = (curRank - 1) * 4;
  if (hand[wildIx] === 0) return out;
  out[at] = 1;
  const val = (ix) => (ix !== wildIx ? hand[ix] : 0);
  let rock = 0;
  for (let i = 0; i < 4 && !rock; i++) {
    let right = 5;
    const temp = [0, 1, 2, 3, 4].map((j) => val(i + j * 4));
    while (right <= 12) {
      if (temp.filter((x) => x === 0).length <= 1) {
        rock = 1;
        break;
      }
      temp.push(val(i + right * 4));
      temp.shift();
      right++;
    }
  }
  out[at + 1] = rock;
  const count = new Array(13).fill(0);
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 13; j++) if (hand[i + j * 4] !== 0 && i + j * 4 !== wildIx) count[j]++;
  const most = Math.max(...count);
  const from = most >= 6 ? 2 : most === 5 ? 3 : most === 4 ? 4 : most === 3 ? 5 : most === 2 ? 6 : 7;
  for (let k = from; k < 8; k++) out[at + k] = 1;
  let run = 0;
  for (let i = 0; i < 13; i++) {
    if (count[i] !== 0) {
      run++;
      if (i >= 1) {
        if ((count[i] === 2 && count[i - 1] >= 3) || (count[i] >= 3 && count[i - 1] === 2)) out[at + 9] = 1;
        else if (count[i] === 2 && count[i - 1] === 2) out[at + 11] = 1;
      }
      if (i >= 2) {
        const [a, b, c] = [count[i - 2], count[i - 1], count[i]];
        if ((a === 1 && b >= 2 && c >= 2) || (a >= 2 && b === 1 && c >= 2) || (a >= 2 && b >= 2 && c === 1))
          out[at + 10] = 1;
      }
    } else run = 0;
  }
  if (run >= 4) out[at + 8] = 1;
  return out;
}

const oneHot = (out, at, size, k) => {
  for (let i = 0; i < size; i++) out[at + i] = 0;
  out[at + k] = 1;
};

// prepare()'s state part (x_no_action, 513 numbers) for seat p.
export function stateFeatures(g, p, tracker = trackerOf(g), out = new Float32Array(DZ_STATE_DIM)) {
  const handNums = g.hands[p].map(cardNum);
  card2array(handNums, out, 0);
  const curRank = g.level - 1; // client's RANK: 2 -> 1, ..., A -> 13
  procUniversal(out.subarray(0, 54), curRank, out, 54);
  // Cards in the other three hands: two of each, less our hand and every
  // card played this hand (the client subtracts its hand at its first
  // decision and every card the others play).
  const other = new Array(54).fill(2);
  for (const n of handNums) other[n]--;
  for (const { move } of g.playedCards) for (const c of move.cards) other[cardNum(c)]--;
  const otherNums = [];
  for (let i = 0; i < 54; i++) for (let k = 0; k < other[i]; k++) otherNums.push(i);
  card2array(otherNums, out, 66);
  const seq = tracker.seq;
  card2array(seq.length ? seq[seq.length - 1] : [-1], out, 120);
  const mate = (p + 2) % 4;
  const mateHist = tracker.history[mate];
  card2array(mateHist.length && !tracker.over.includes(mate) ? mateHist[mateHist.length - 1] : [-1], out, 174);
  [1, 2, 3].forEach((d, k) => {
    const h = tracker.history[(p + d) % 4];
    card2array(h.length ? h.flat() : [], out, 228 + 54 * k);
  });
  [1, 2, 3].forEach((d, k) => oneHot(out, 390 + 28 * k, 28, tracker.remaining[(p + d) % 4]));
  oneHot(out, 474, 13, g.levels[p % 2] - 2);
  oneHot(out, 487, 13, g.levels[(p + 1) % 2] - 2);
  oneHot(out, 500, 13, g.level - 2);
  return out;
}

export const actionFeatures = (m) => card2array(m ? m.cards.map(cardNum) : []);

const codeKey = (cards) =>
  cards
    .map((c) => `${c.r}${c.s}`)
    .sort()
    .join(",");

// Every choice of cards for the same move. Our engine lists one choice of
// cards per pattern (moves()); the platform lists each choice of suits and
// each placement of the wild hearts, and DanZero's network reads the cards.
// Each place in the pattern (a rank, from the move's cards as played) is
// filled by a card of that rank from the hand, or by a wild heart (never for
// a joker); a straight flush keeps its suit. The card sets are what the
// network sees, so variants with the same cards are listed once.
export function suitVariants(m, hand, level) {
  if (!m) return [m];
  const isWild = (c) => c.r === level && c.s === "♥";
  const flushSuit = /flush/i.test(m.type) ? m.as.find((a, i) => !isWild(m.cards[i]) || a.s !== "♥")?.s : null;
  const slots = new Map();
  for (const a of m.as) slots.set(a.r, (slots.get(a.r) ?? 0) + 1);
  const ranks = [...slots.keys()];
  const wilds = hand.filter(isWild);
  const pools = ranks.map((r) => hand.filter((c) => c.r === r && !isWild(c) && (!flushSuit || c.s === flushSuit)));
  const out = [],
    seen = new Set();
  const choose = (pool, k) => {
    const res = [],
      keys = new Set();
    const rec = (start, acc) => {
      if (acc.length === k) {
        const key = codeKey(acc);
        if (!keys.has(key)) {
          keys.add(key);
          res.push(acc.slice());
        }
        return;
      }
      for (let i = start; i < pool.length; i++) {
        acc.push(pool[i]);
        rec(i + 1, acc);
        acc.pop();
      }
    };
    rec(0, []);
    return res;
  };
  const rec = (i, wildLeft, acc) => {
    if (i === ranks.length) {
      const cards = acc.flat();
      const key = codeKey(cards);
      // Wild hearts alone are a single or a pair of the level, listed as such;
      // a straight in one suit (wilds included) may be only the straight
      // flush, so it is kept only if the engine reads it as this move.
      if (cards.every(isWild) && m.as[0].r !== level) return;
      if (m.type === "Straight" && new Set(cards.map((c) => c.s)).size <= 2 && !moves(cards, level, null, true).some((x) => x.key === m.key))
        return;
      if (!seen.has(key)) {
        seen.add(key);
        out.push({ ...m, cards });
      }
      return;
    }
    const r = ranks[i],
      k = slots.get(r);
    const maxWild = r >= 15 ? 0 : Math.min(k, wildLeft);
    for (let j = 0; j <= maxWild; j++)
      for (const nat of choose(pools[i], k - j)) {
        acc.push([...nat, ...wilds.slice(wilds.length - wildLeft, wilds.length - wildLeft + j)]);
        rec(i + 1, wildLeft - j, acc);
        acc.pop();
      }
  };
  rec(0, wilds.length, []);
  return out.length ? out : [m];
}

// Where one card set can be played as moves of two types, OpenGuanDan lists
// the types in this order (a full house before the bomb, a straight before
// the straight flush), and DanZero, which values the cards only, plays the
// first: so do we. Between two readings of one type (a full house's triple,
// a straight's top card) its order is not known here, and the first in our
// engine's order is kept (the seat plays DanZero's own reading at its real
// decisions; see benchmark/seat.mjs).
const TYPE_ORDER = [
  (t) => t === "Single",
  (t) => t === "Pair",
  (t) => t === "Triple",
  (t) => t === "Full house",
  (t) => t === "Straight",
  (t) => t === "Tube" || t === "Plate",
  (t) => /^\d+-card bomb$/.test(t),
  (t) => t === "Straight flush",
  (t) => t === "Four-joker bomb",
];
const typeRank = (m) => {
  const i = TYPE_ORDER.findIndex((f) => f(m.type));
  return i < 0 ? TYPE_ORDER.length : i;
};

// The platform's legal actions in our engine: every play that beats the
// table (or any lead), each choice of cards listed (suitVariants), and
// passing when there is a play to beat. Card sets that repeat are listed
// once, in the reading the platform lists first: the network gives them the
// same value.
export function legalActions(g, p) {
  const hand = g.hands[p];
  const out = [],
    at = new Map();
  for (const m of moves(hand, g.level, g.trick?.move))
    for (const v of suitVariants(m, hand, g.level)) {
      const key = codeKey(v.cards);
      const i = at.get(key);
      if (i === undefined) {
        at.set(key, out.length);
        out.push(v);
      } else if (typeRank(v) < typeRank(out[i])) out[i] = v;
    }
  if (g.trick) out.push(null);
  return out;
}

export function loadDanZero(json) {
  const layers = json.layers.map(({ w, b }) => {
    const n = w.length,
      m = b.length,
      flat = new Float32Array(n * m);
    for (let i = 0; i < n; i++) flat.set(w[i], i * m);
    return { n, m, w: flat, b: Float32Array.from(b) };
  });
  const shapes = layers.map((l) => `${l.n}x${l.m}`).join(",");
  if (shapes !== "567x512,512x512,512x512,512x512,512x512,512x1")
    throw Error(`Not DanZero's network: ${shapes}`);
  return { layers, h: new Float64Array(512), h2: new Float64Array(512), base: new Float64Array(512) };
}

// The value of each action (Float64Array), for a state from stateFeatures.
export function dzValues(net, state, actions) {
  const [first, ...rest] = net.layers;
  const base = net.base;
  for (let j = 0; j < 512; j++) base[j] = first.b[j];
  for (let i = 0; i < DZ_STATE_DIM; i++) {
    const x = state[i];
    if (x === 0) continue;
    const row = i * 512;
    for (let j = 0; j < 512; j++) base[j] += x * first.w[row + j];
  }
  const out = new Float64Array(actions.length);
  for (let a = 0; a < actions.length; a++) {
    let h = net.h,
      h2 = net.h2;
    h.set(base);
    const act = actions[a];
    for (let k = 0; k < DZ_ACTION_DIM; k++) {
      const x = act[k];
      if (x === 0) continue;
      const row = (DZ_STATE_DIM + k) * 512;
      for (let j = 0; j < 512; j++) h[j] += x * first.w[row + j];
    }
    for (let j = 0; j < 512; j++) h[j] = Math.tanh(h[j]);
    for (let li = 0; li < rest.length; li++) {
      const { m, w, b } = rest[li];
      for (let j = 0; j < m; j++) h2[j] = b[j];
      for (let i = 0; i < 512; i++) {
        const x = h[i];
        if (x === 0) continue;
        const row = i * m;
        for (let j = 0; j < m; j++) h2[j] += x * w[row + j];
      }
      if (li < rest.length - 1) for (let j = 0; j < m; j++) h2[j] = Math.tanh(h2[j]);
      [h, h2] = [h2, h];
    }
    out[a] = h[0];
  }
  return out;
}

const argmax = (q) => {
  let best = 0;
  for (let i = 1; i < q.length; i++) if (q[i] > q[best]) best = i;
  return best;
};

// The network's choice for seat p of game g, from the given legal actions.
export function dzChoose(net, g, p, options = legalActions(g, p), state) {
  if (options.length <= 1) return { index: 0, values: null };
  const s = state ?? stateFeatures(g, p);
  const values = dzValues(net, s, options.map(actionFeatures));
  return { index: argmax(values), values };
}

// client0.py tribute(): pay the second offered card when the first is the
// level's heart, otherwise the first.
export function tributeIndex(msg) {
  const first = msg.actionList[0];
  return first[2].includes("H" + msg.curRank) ? 1 : 0;
}

// The platform's rank character of a code, and the client's card values
// (card_val in back_action), with the level's rank at 15.
const rankChar = (code) => code[code.length - 1];

// util.py combine_handcards on the platform's codes: singles, pairs,
// triples and bombs by rank (a straight and a straight flush taken out
// first when the hand holds one), and the size of each bomb by rank.
export function combineHandcards(handCards, rank, cardVal) {
  const hand = [...handCards].sort((a, b) => cardVal[rankChar(a)] - cardVal[rankChar(b)]);
  const bombInfo = {};
  const groups = (cards, withBombInfo) => {
    const g = { Single: [], Pair: [], Trips: [], Bomb: [] };
    let start = 0;
    for (let i = 1; i <= cards.length; i++) {
      if (i === cards.length || rankChar(cards[i]) !== rankChar(cards[i - 1])) {
        const n = i - start;
        if (n === 1) g.Single.push(cards[i - 1]);
        else if (n === 2) g.Pair.push(cards.slice(start, i));
        else if (n === 3) g.Trips.push(cards.slice(start, i));
        else {
          g.Bomb.push(cards.slice(start, i));
          if (withBombInfo) bombInfo[rankChar(cards[start])] = n;
        }
        start = i;
      }
    }
    return g;
  };
  const cards = groups(hand, true);
  // Ranks outside bombs, the level and the jokers, counted for straights.
  let temp = hand.filter((c) => ![rank, "B", "R"].includes(rankChar(c)));
  for (const b of cards.Bomb)
    if (![rank, "B", "R"].includes(rankChar(b[0]))) for (const c of b) temp.splice(temp.indexOf(c), 1);
  const s2v = { A: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, T: 10, J: 11, Q: 12, K: 13 };
  const cardre = new Array(14).fill(0);
  for (const c of temp) cardre[s2v[rankChar(c)]]++;
  let st = [],
    minnum = 10,
    mintwonum = 10;
  const tally = (vals) => {
    let zero = 0,
      one = 0,
      two = 0;
    for (const j of vals) {
      if (j - 1 === 0) zero++;
      if (j - 1 === 1) one++;
      if (j - 1 === 2) two++;
    }
    return [zero, one, two];
  };
  for (let i = 1; i < cardre.length - 4; i++) {
    const win = cardre.slice(i, i + 5);
    if (win.includes(0)) continue;
    const [zeronum, onenum, twonum] = tally(win);
    if (zeronum > onenum && minnum >= onenum) {
      if (st.length === 0) {
        if (zeronum >= onenum + twonum) {
          st.push(i);
          minnum = onenum;
          mintwonum = twonum;
        }
      } else if (minnum === onenum) {
        if (i === 1) {
          if (mintwonum > twonum && zeronum >= onenum + twonum) {
            st = [i];
            minnum = onenum;
            mintwonum = twonum;
          }
        } else if (mintwonum >= twonum && zeronum >= onenum + twonum) {
          st = [i];
          minnum = onenum;
          mintwonum = twonum;
        }
      } else if (zeronum >= onenum + twonum) {
        st = [i];
        minnum = onenum;
        mintwonum = twonum;
      }
    }
  }
  if (!cardre.slice(10).includes(0) && cardre[1] !== 0) {
    let [zeronum, onenum, twonum] = tally(cardre.slice(10));
    if (cardre[1] - 1 === 0) zeronum++;
    if (cardre[1] - 1 === 1) onenum++;
    if (cardre[1] - 1 === 2) twonum++;
    if (zeronum > onenum && minnum >= onenum) {
      if (st.length === 0) {
        if (zeronum >= onenum + twonum) st.push(10);
      } else if (minnum === onenum) {
        if (mintwonum >= twonum && zeronum >= onenum + twonum) st = [10];
      } else if (zeronum >= onenum + twonum) st = [10];
    }
  }
  const straight = [];
  if (st.length)
    for (let i = st[0]; i < st[0] + 5; i++) {
      if (1 < i && i < 10) straight.push(String(i));
      if (i % 13 === 1) straight.push("A");
      if (i === 10) straight.push("T");
      if (i === 11) straight.push("J");
      if (i === 12) straight.push("Q");
      if (i === 13) straight.push("K");
    }
  const color = { S: 0, H: 1, C: 2, D: 3 },
    revColor = ["S", "H", "C", "D"];
  const sttemp = [0, 1, 2, 3].map(() => [0, 0, 0, 0, 0]);
  let k = 0;
  for (let i = 0; i < hand.length - 1; i++)
    if (straight.includes(rankChar(hand[i]))) {
      sttemp[color[hand[i][0]]][k]++;
      if (rankChar(hand[i]) !== rankChar(hand[i + 1])) k++;
    }
  let flushSuit = -1;
  for (let i = 0; i < 4; i++) if (sttemp[i].every((x) => x > 0)) flushSuit = i;
  const tmp = [],
    flushTmp = [],
    now = [];
  if (flushSuit >= 0) {
    for (const r of straight) flushTmp.push(revColor[flushSuit] + r);
    for (const c of hand) if (!flushTmp.includes(c)) now.push(c);
  } else {
    const need = straight.slice();
    for (const c of hand) {
      const ix = need.indexOf(rankChar(c));
      if (ix >= 0) {
        tmp.push(c);
        need.splice(ix, 1);
      } else now.push(c);
    }
  }
  const out = groups(now, false);
  out.Straight = [];
  out.StraightFlush = [];
  if (tmp.length === 5) {
    if (rankChar(tmp[4]) === "A" && rankChar(tmp[3]) === "5") out.Straight.push([tmp[4], ...tmp.slice(0, 4)]);
    else out.Straight.push(tmp);
  }
  if (flushTmp.length === 5) out.StraightFlush.push(flushTmp);
  return [out, bombInfo];
}

// client0.py back_action(): the card to return, from the platform's "back"
// message, our seat and the tribute notice's result. `randint(n)` draws
// from 0 to n - 1.
export function backIndex(msg, mypos, tributeResult, randint) {
  const rank = msg.curRank;
  const list = msg.actionList;
  const handCards = msg.handCards;
  const cardVal = { 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, T: 10, J: 11, Q: 12, K: 13, A: 14, B: 16, R: 17 };
  cardVal[rank] = 15;
  const val = { 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, T: 10 };
  const flagTJQ = (xs) => {
    let t = false,
      j = false,
      q = false;
    for (const x of xs) {
      const r = rankChar(x[0]);
      if (r === "T") t = true;
      if (r === "J") j = true;
      if (r === "Q") q = true;
    }
    return [t, j, q];
  };
  const indexOfCard = (target) => list.findIndex((a) => a[2][0] === target);
  const chooseSingle = (singles) => {
    let tributePos;
    for (const r of tributeResult) if (r[1] === mypos) tributePos = r[0];
    if ((Number(tributePos) + Number(mypos)) % 2 !== 0) {
      for (const c of singles) {
        if (["H5", "HT"].includes(c)) return c;
        if (["S5", "C5", "D5", "ST", "CT", "DT"].includes(c)) return c;
      }
      return singles[randint(singles.length)];
    }
    // A rank character is a digit except "T" here (all values are 10 or less).
    const low = singles.filter((c) => rankChar(c) !== "T" && Number(rankChar(c)) < 5);
    if (low.length) return low[randint(low.length)];
    return singles[randint(singles.length)];
  };
  const choosePair = (pairs, all) => {
    if (pairs.length < 3) return pairs[0][0];
    for (let i = 0; i < pairs.length; i++) {
      let flag = false;
      const v = (x) => val[rankChar(x[0])];
      if (i >= 2 && v(pairs[i - 2]) === v(pairs[i - 1]) - 1 && v(pairs[i - 1]) === v(pairs[i]) - 1) flag = true;
      if (1 <= i && i <= pairs.length - 2 && v(pairs[i - 1]) === v(pairs[i]) - 1 && v(pairs[i]) === v(pairs[i + 1]) - 1)
        flag = true;
      if (i <= pairs.length - 3 && v(pairs[i]) === v(pairs[i + 1]) - 1 && v(pairs[i + 1]) === v(pairs[i + 2]) - 1)
        flag = true;
      if (rankChar(pairs[i][0]) === "9") {
        const [t, j] = flagTJQ(all);
        if (t && j) flag = true;
      }
      if (rankChar(pairs[i][0]) === "T") {
        const [, j, q] = flagTJQ(all);
        if (j && q) flag = true;
      }
      if (!flag) return pairs[i][0];
    }
    return pairs[0][0];
  };
  const chooseTrips = (trips, all) => {
    if (trips.length < 2) return trips[0][0];
    for (let i = 0; i < trips.length; i++) {
      let flag = false;
      const v = (x) => val[rankChar(x[0])];
      if (i >= 1 && v(trips[i - 1]) === v(trips[i]) - 1) flag = true;
      if (i <= trips.length - 2 && v(trips[i]) === v(trips[i + 1]) - 1) flag = true;
      if (rankChar(trips[i][0]) === "T") {
        const [, j] = flagTJQ(all);
        if (j) flag = true;
      }
      if (!flag) return trips[i][0];
    }
    return trips[0][0];
  };
  const chooseBomb = (bombs, info) => {
    // Python iterates a dict in insertion order: the ranks in hand order.
    for (const [key, value] of Object.entries(info))
      if (value > 4) for (const b of bombs) for (const c of b) if (rankChar(c) === key) return c;
    return bombs[0][0];
  };
  const [combined, bombInfo] = combineHandcards(handCards, rank, cardVal);
  const low = (c) => cardVal[rankChar(c)] <= 10;
  const t = {
    Single: combined.Single.filter(low),
    Trips: combined.Trips.filter((x) => low(x[0])),
    Pair: combined.Pair.filter((x) => low(x[0])),
    Bomb: combined.Bomb.filter((x) => low(x[0])),
  };
  const info = {};
  for (const [key, v] of Object.entries(bombInfo)) if (cardVal[key] <= 10) info[key] = v;
  let card;
  if (t.Single.length) card = chooseSingle(t.Single);
  else if (t.Trips.length) card = chooseTrips(t.Trips, combined.Trips);
  else if (t.Pair.length) card = choosePair(t.Pair, combined.Pair);
  else if (t.Bomb.length) card = chooseBomb(t.Bomb, info);
  else {
    const lows = handCards.filter(low);
    card = lows[randint(lows.length)];
  }
  return indexOfCard(card);
}

// util.py card2num on one of the platform's actions: the numbers of its
// cards ([] for a pass, whose cards field is the string "PASS").
const PLATFORM_SUIT = { H: 0, S: 1, C: 2, D: 3 };
const PLATFORM_RANK = { 2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, T: 8, J: 9, Q: 10, K: 11, A: 12 };
export function codeNum(code) {
  if (code === "SB") return 52;
  if (code === "HR") return 53;
  const s = PLATFORM_SUIT[code[0]],
    r = PLATFORM_RANK[code[1]];
  return s === undefined || r === undefined || code.length !== 2 ? null : s * 13 + r;
}
export function platformNums(action) {
  const cards = action?.[2];
  if (!Array.isArray(cards)) return [];
  return cards.map(codeNum).filter((n) => n !== null);
}
