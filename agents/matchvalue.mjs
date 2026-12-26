// What a hand is worth in a match: the chance of winning the match from the
// levels it leads to, instead of the levels it wins.
//
// Both sides are taken to be equally strong, and every hand to end 1-2, 1-3
// or 1-4 with the chances in SHARES whoever wins it. Then the chance that
// team 0 wins from each state (both levels, whose level is played, and the
// failed attempts at A) follows from the match rules of
// rules/competition.mjs, by repeated substitution until it stands still.
//
// The two differ most near A. A side playing its A wins the match with 1-2 or
// 1-3 but gains nothing from 1-4, and with both sides far from A a level more
// is worth about the same everywhere.

// Shares of 1-2, 1-3 and 1-4 among finished hands, from 20,000 hands of the
// tuned Expert against itself (results/tuning/deep/shares.jsonl).
export const SHARES = Object.freeze([0.564, 0.121, 0.315]);

const DELTAS = [3, 2, 1];
const MAX_FAILS = 4;
const index = (a, b, d, fa, fb) => ((((a - 2) * 13 + (b - 2)) * 2 + d) * MAX_FAILS + fa) * MAX_FAILS + fb;

// The state after `winner` finishes first with its partner in place 2, 3 or
// 4: a number (the match is over; 1 when team 0 won) or the next state.
export function after(levels, declarer, failures, winner, place, rules) {
  const level = levels[declarer],
    l = levels.slice(),
    f = failures.slice();
  if (winner === declarer && level === 14 && place <= 3) return winner === 0 ? 1 : 0;
  let reset = false;
  if (level === 14) {
    if (rules.aceFailure === "any" || (rules.aceFailure === "partnerLast" && winner === declarer)) f[declarer]++;
    if (f[declarer] >= rules.aceFailLimit) {
      l[declarer] = 2;
      f[declarer] = 0;
      reset = true;
    }
  }
  if (winner !== declarer || !reset) l[winner] = Math.min(14, l[winner] + DELTAS[place - 2]);
  return { levels: l, declarer: winner, failures: f };
}

const tables = new Map();
function table(rules) {
  if (tables.has(rules.name)) return tables.get(rules.name);
  const V = new Float64Array(13 * 13 * 2 * MAX_FAILS * MAX_FAILS).fill(0.5);
  const at = (s) => (typeof s === "number" ? s : V[index(...s.levels, s.declarer, ...clip(s.failures))]);
  for (let round = 0, change = 1; change > 1e-10 && round < 2000; round++) {
    change = 0;
    for (let a = 14; a >= 2; a--)
      for (let b = 14; b >= 2; b--)
        for (let d = 0; d < 2; d++)
          for (let fa = 0; fa < MAX_FAILS; fa++)
            for (let fb = 0; fb < MAX_FAILS; fb++) {
              let v = 0;
              for (const w of [0, 1])
                for (let k = 0; k < 3; k++) v += 0.5 * SHARES[k] * at(after([a, b], d, [fa, fb], w, k + 2, rules));
              const i = index(a, b, d, fa, fb);
              change = Math.max(change, Math.abs(v - V[i]));
              V[i] = v;
            }
  }
  tables.set(rules.name, V);
  return V;
}
const clip = (f) => f.map((x) => Math.min(x, MAX_FAILS - 1));

// Team 0's chance of winning the match from a state.
export function winChance(levels, declarer, failures, rules) {
  return table(rules)[index(...levels, declarer, ...clip(failures))];
}

// The value to `team` of every result of the hand in play, as a function of
// the levels it wins (1 to 3) or loses (-1 to -3), scaled so that 1-2 against
// 1-2 is worth 6 as it is in levels. Without match rules (a single hand, or
// the plain engine) the value is the levels themselves.
export function handValues(g, team) {
  const out = [-3, -2, -1, 0, 1, 2, 3];
  if (!g.rules) return out;
  const chance = (winner, delta) => {
    const s = after(g.levels, g.declarer, g.failures, winner, 5 - delta, g.rules),
      v = typeof s === "number" ? s : winChance(s.levels, s.declarer, s.failures, g.rules);
    return team === 0 ? v : 1 - v;
  };
  const v = out.map((r) => (r === 0 ? 0 : chance(r > 0 ? team : 1 - team, Math.abs(r))));
  const low = v[0], high = v[6];
  if (!(high > low)) return out;
  return v.map((x, i) => (i === 3 ? 0 : (6 * (x - low)) / (high - low) - 3));
}
