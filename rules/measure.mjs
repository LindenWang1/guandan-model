// How often the return-tribute differences (D5, D6, D7 in rules/RULES.md)
// come up in real play. Plays whole matches between the engine's "hard" AI
// under the official rules from fixed seeds and, at every tribute paid,
// asks what each ruleset would let the receiver hand back.
//
//   node rules/measure.mjs [matches=200] [firstSeed=1]
//
// Prints JSON. The same arguments always print the same numbers.

import { chooseAI } from "../fast/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { CompetitionGame, returnCandidates } from "./competition.mjs";

const matches = Number(process.argv[2] ?? 200);
const firstSeed = Number(process.argv[3] ?? 1);

const count = {
  matches,
  firstSeed,
  hands: 0,
  handsWithTribute: 0,
  tributesPaid: 0,
  resisted: 0,
  receivedCardReturnableOfficially: 0, // D6: forbidden in the web game
  levelCardReturnableOfficially: 0, // D5: forbidden in OpenGuanDan
  officialNotEqualOpenGuanDan: 0,
  officialNotEqualWebGame: 0,
  noCardOf10OrLess: 0, // D7
};
const same = (a, b) =>
  a.length === b.length && a.every((c, i) => c.id === b[i].id);

for (let seed = firstSeed; seed < firstSeed + matches; seed++) {
  const g = new CompetitionGame({ random: seeded(seed), manualTribute: true });
  const ai = seeded(seed * 7919);
  while (g.phase !== "game-over" && g.round < 400) {
    g.deal();
    count.hands++;
    if (g.tributes.length) count.handsWithTribute++;
    count.resisted += g.tributes.some((t) => t.kind === "resist");
    for (const item of [...g.returns]) {
      count.tributesPaid++;
      const hand = g.hands[item.from];
      const official = returnCandidates(hand, g.level, item.received, "official");
      const ogd = returnCandidates(hand, g.level, item.received, "openguandan");
      const web = returnCandidates(hand, g.level, item.received, "webgame");
      if (!hand.some((c) => c.r <= 10)) count.noCardOf10OrLess++;
      if (official.some((c) => c.id === item.received)) count.receivedCardReturnableOfficially++;
      if (official.some((c) => c.r === g.level)) count.levelCardReturnableOfficially++;
      if (!same(official, ogd)) count.officialNotEqualOpenGuanDan++;
      if (!same(official, web)) count.officialNotEqualWebGame++;
    }
    while (g.phase === "tribute") {
      const item = g.returns[0];
      g.returnTribute(g.returnOptions(item.from)[0].id, item.from);
    }
    while (g.phase === "playing") {
      const p = g.turn,
        m = chooseAI(g, p, "hard", ai);
      if (m) g.play(p, m.cards.map((c) => c.id), m.key);
      else g.pass(p);
    }
  }
}
const share = (n) => Math.round((1000 * n) / count.tributesPaid) / 10;
count.percentOfTributes = {
  receivedCardReturnableOfficially: share(count.receivedCardReturnableOfficially),
  levelCardReturnableOfficially: share(count.levelCardReturnableOfficially),
  officialNotEqualOpenGuanDan: share(count.officialNotEqualOpenGuanDan),
  officialNotEqualWebGame: share(count.officialNotEqualWebGame),
};
console.log(JSON.stringify(count, null, 2));
