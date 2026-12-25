import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as slow from "../game/dist/engine.js";
import * as fast from "../fast/dist/engine.js";
import { EXPERT_LINES, build, HEADER } from "../fast/build.mjs";
import { seeded } from "../game/ai/arena.mjs";

const deckCard = (id) => slow.deck().find((c) => c.id === id) ?? assert.fail(id);

test("fast/dist is up to date and changes only moves() and two lines of the Expert AI", () => {
  const files = build();
  for (const [name, text] of Object.entries(files))
    assert.equal(readFileSync(new URL(`../fast/dist/${name}`, import.meta.url), "utf8"), text, name);
  const game = (name) => readFileSync(new URL(`../game/dist/${name}`, import.meta.url), "utf8");
  assert.equal(files["scorebook.js"], game("scorebook.js"));
  const swap = (text, [line, faster]) => text.replace(line, faster);
  assert.equal(files["expert-ai.js"], EXPERT_LINES.reduce(swap, game("expert-ai.js")));
  // Outside moves() and its helpers, engine.js is the original byte for byte.
  const original = readFileSync(new URL("../game/dist/engine.js", import.meta.url), "utf8");
  const copy = files["engine.js"].slice(HEADER.length);
  const start = original.indexOf("export function moves(");
  const end = original.indexOf("export function label(");
  assert.ok(copy.startsWith(original.slice(0, start)));
  assert.ok(copy.endsWith(original.slice(end)));
});

test("moves() agrees with the original on random positions", () => {
  const random = seeded(42);
  let listed = 0;
  for (let i = 0; i < 1500; i++) {
    const cards = slow.shuffled(random);
    const size = random() < 0.8 ? 1 + Math.floor(random() * 27) : 28 + Math.floor(random() * 54);
    const level = 2 + Math.floor(random() * 13);
    const hand = cards.slice(0, size);
    const options = slow.moves(cards.slice(size, size + 27), level);
    const previous = random() < 0.6 ? (options[Math.floor(random() * options.length)] ?? null) : null;
    const exact = random() < 0.1;
    const a = slow.moves(hand, level, previous, exact);
    assert.deepStrictEqual(fast.moves(hand, level, previous, exact), a, `position ${i}`);
    assert.deepStrictEqual(fast.moves(hand, level, previous, exact, true), a.filter((m) => !m.bomb).slice(0, 1));
    listed += a.length;
  }
  assert.ok(listed > 20000, `only ${listed} moves listed`);
});

test("moves() agrees on hand-picked hard cases", () => {
  const cases = [
    // Empty hand, single wild, two wilds as a pair at another level.
    [[], 2],
    [["0-2-♥"], 2],
    [["0-2-♥", "1-2-♥"], 5],
    [["0-5-♥", "1-5-♥"], 5],
    // Four jokers, and jokers with a wild (a wild never stands in for a joker).
    [["0-15", "1-15", "0-16", "1-16"], 2],
    [["0-15", "0-16", "1-16", "0-7-♥"], 7],
    // A flush and a mixed straight of the same ranks; with and without a wild.
    [["0-3-♠", "0-4-♠", "0-5-♠", "0-6-♠", "0-7-♠", "1-5-♦"], 2],
    [["0-3-♠", "0-4-♠", "0-5-♠", "0-6-♠", "0-9-♥"], 9],
    [["0-14-♣", "0-2-♣", "0-3-♣", "0-4-♣", "0-5-♣", "1-14-♦"], 10],
    [["0-10-♦", "0-11-♦", "0-12-♦", "0-13-♦", "0-14-♦"], 14],
    // Bombs of every size with wilds filling in.
    [["0-8-♠", "1-8-♠", "0-8-♣", "1-8-♣", "0-8-♦", "1-8-♦", "0-8-♥", "1-8-♥", "0-3-♥", "1-3-♥"], 3],
  ];
  for (const [ids, level] of cases) {
    const hand = ids.map(deckCard);
    for (const exact of [false, true]) {
      const plain = slow.moves(hand, level, null, exact);
      assert.deepStrictEqual(fast.moves(hand, level, null, exact), plain, ids.join(" "));
      for (const previous of plain.slice(0, 12))
        assert.deepStrictEqual(fast.moves(hand, level, previous, exact), slow.moves(hand, level, previous, exact));
    }
  }
});

test("whole hands play out identically under both engines", () => {
  const play = (engine, seed, levels) => {
    const g = new engine.Game({ random: seeded(seed), manualTribute: true });
    g.deal();
    const ai = seeded(seed ^ 0x9e3779b9);
    while (g.phase === "playing") {
      const m = engine.chooseAI(g, g.turn, levels[g.turn % 2], ai);
      if (m) g.play(g.turn, m.cards.map((c) => c.id), m.key);
      else g.pass(g.turn);
    }
    return { history: g.history, result: g.result, played: g.playedCards };
  };
  for (const [seed, levels] of [
    [1, ["expert", "hard"]],
    [2, ["easy", "normal"]],
    [3, ["hard", "expert"]],
    [4, ["expert", "expert"]],
  ])
    assert.deepStrictEqual(play(fast, seed, levels), play(slow, seed, levels), `seed ${seed}`);
});
