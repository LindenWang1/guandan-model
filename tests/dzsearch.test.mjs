import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { chooseAI } from "../fast/dist/engine.js";
import { seeded } from "../game/ai/arena.mjs";
import { recordPlay, legalActions } from "../agents/danzero.mjs";
import { makeDzSearch, startDzServer } from "../agents/dzsearch.mjs";
import { loadBelief } from "../agents/belief.mjs";
import { CompetitionGame } from "../rules/competition.mjs";

// Needs DanZero's checkpoint (benchmark/fetch.sh), which git does not hold.
const MODEL = ".cache/benchmark/Danzero_plus/wintest/danzero/q_network.ckpt";
const skip = existsSync(MODEL) ? false : "DanZero's checkpoint is not in .cache (run benchmark/fetch.sh)";

// A hand played by Expert up to seat 0's first choice with `cardsLeft`
// cards or fewer and more than one legal action. The other seats' hands are
// then dealt again at random from their cards, keeping each seat's count,
// with `fill` as the random source.
function position(seed, cardsLeft, fill) {
  const g = new CompetitionGame({ ruleset: "openguandan", random: seeded(seed) });
  g.deal();
  g.dzEvents = [];
  const random = seeded(seed + 1);
  while (g.phase === "playing") {
    const p = g.turn;
    if (p === 0 && g.hands[0].length <= cardsLeft && legalActions(g, 0).length > 1) {
      const others = [1, 2, 3].flatMap((q) => g.hands[q]);
      const r = seeded(fill);
      for (let i = others.length - 1; i > 0; i--) {
        const j = Math.floor(r() * (i + 1));
        [others[i], others[j]] = [others[j], others[i]];
      }
      let at = 0;
      for (const q of [1, 2, 3]) {
        const n = g.hands[q].length;
        g.hands[q] = others.slice(at, at + n);
        at += n;
      }
      return g;
    }
    recordPlay(g, p, chooseAI(g, p, "expert", random));
  }
  return null;
}

const keyOf = (m) => (m ? m.cards.map((c) => c.id).sort().join(",") : "PASS");

test("dzsearch never reads the other seats' hands", { skip }, () => {
  const server = startDzServer({ model: MODEL });
  try {
    let hash = null;
    const hashed = {
      values(positions) {
        for (const x of positions) {
          hash.update(Buffer.from(x.state.buffer, x.state.byteOffset, x.state.byteLength));
          for (const a of x.actions) hash.update(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
        }
        return server.values(positions);
      },
    };
    const belief = loadBelief(JSON.parse(readFileSync("models/match/belief.json", "utf8")));
    let searched = 0,
      positions = 0;
    for (let seed = 1; positions < 4 && seed < 40; seed++) {
      const runs = [11, 22].map((fill) => {
        const g = position(seed, 12, fill);
        if (!g) return null;
        const search = makeDzSearch(hashed, belief, { worlds: 4, candidates: 2, pass: 1, maxCards: 20 });
        hash = createHash("sha256");
        const m = search.play(g, 0);
        return { move: keyOf(m), hash: hash.digest("hex"), searched: search.stats.searched, hands: g.hands.map((h) => keyOf({ cards: h })) };
      });
      if (!runs[0]) continue;
      positions++;
      // The fills differ, so a search that read them would differ too.
      assert.notDeepEqual(runs[0].hands.slice(1), runs[1].hands.slice(1));
      assert.equal(runs[0].hands[0], runs[1].hands[0]);
      assert.equal(runs[1].move, runs[0].move);
      assert.equal(runs[1].hash, runs[0].hash, "the network saw different inputs");
      searched += runs[0].searched;
    }
    assert.equal(positions, 4);
    assert.ok(searched >= 2, `${searched} searched choices`);
  } finally {
    server.close();
  }
});
