// Checks the levels of every recorded OpenGuanDan match.
//
//   node benchmark/levels.mjs results/benchmark/baseline.json [more results...]
//
// Rebuilds each match's levels from its hands, using the rules the seat
// follows (benchmark/seat.mjs, rules/RULES.md D1): the level played is the
// level of the team that won the last hand; a team on A that wins with its
// partner last has failed an Ace attempt, and its 4th failure sends it back
// to 2; a team's failures start again from 0 once it is off A; a team on A
// that wins with its partner not last passes A and ends the match. Each
// hand's level is compared with the level OpenGuanDan recorded, the number
// of resets with OpenGuanDan's count, and a match that passes A must end
// there. Matches that ended in an error are skipped. Exits with 1 on any
// difference.

import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"];
export const levelOf = (rank) => {
  const i = RANKS.indexOf(rank);
  if (i < 0) throw Error(`Unknown rank: ${rank}`);
  return i + 2;
};

// Returns { problems, resets } for one recorded match ({ hands: [{ order,
// rank }], resets }). problems is empty when every hand agrees.
export function checkLevels(match) {
  const levels = [2, 2],
    failures = [0, 0],
    problems = [];
  let declarer = null,
    resets = 0;
  for (const [i, h] of match.hands.entries()) {
    const expected = declarer === null ? 2 : levels[declarer];
    if (levelOf(h.rank) !== expected) {
      problems.push(`hand ${i + 1}: played at ${h.rank}, expected level ${expected}`);
      break;
    }
    const winner = h.order[0] % 2,
      partnerPlace = h.order.indexOf((h.order[0] + 2) % 4) + 1,
      delta = { 2: 3, 3: 2, 4: 1 }[partnerPlace],
      dec = declarer ?? winner;
    if (levels[dec] === 14 && winner === dec) {
      if (partnerPlace === 4) {
        if (++failures[dec] > 3) {
          levels[dec] = 2;
          failures[dec] = 0;
          resets++;
        }
      } else {
        if (i !== match.hands.length - 1)
          problems.push(`hand ${i + 1}: passes A, but the match goes on`);
        return { problems, resets };
      }
    } else levels[winner] = Math.min(14, levels[winner] + delta);
    for (const t of [0, 1]) if (levels[t] !== 14) failures[t] = 0;
    declarer = winner;
  }
  if (!problems.length && resets !== match.resets)
    problems.push(`${resets} resets rebuilt, ${match.resets} recorded`);
  return { problems, resets };
}

// Checks every match of a results file of benchmark/run.mjs.
export function checkResults(results) {
  let matches = 0,
    resets = 0,
    skipped = 0;
  const bad = [];
  for (const m of results.matches) {
    if (m.error) {
      skipped++;
      continue;
    }
    matches++;
    const r = checkLevels(m);
    resets += r.resets;
    if (r.problems.length) bad.push({ id: m.id, problems: r.problems });
  }
  return { matches, skipped, resets, mismatches: bad.length, bad };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const files = process.argv.slice(2);
  if (!files.length) throw Error("Usage: node benchmark/levels.mjs <results.json> [...]");
  let failed = false;
  for (const f of files) {
    const r = checkResults(JSON.parse(readFileSync(f, "utf8")));
    console.log(
      `${f}: ${r.matches} matches (${r.skipped} skipped for errors), ` +
        `${r.resets} resets, ${r.mismatches} with a different level`,
    );
    for (const b of r.bad.slice(0, 10)) console.log(`  ${b.id}: ${b.problems.join("; ")}`);
    failed ||= r.mismatches > 0;
  }
  process.exit(failed ? 1 : 0);
}
