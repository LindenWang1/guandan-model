import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

// The pinned rules from LindenWang1/guandan v3.5.1 (commit 630b460), unmodified.
const PINNED = {
  "dist/engine.js":
    "55a95b5af8784c7477b5f5b69a98607be9316b033162c01ef8ed7de5d4f3d4b4",
  "dist/expert-ai.js":
    "b07b0feb75a1ebb7354ac58e7b3bac0cb93d125c306995d60d76477fe7bc1bde",
  "dist/scorebook.js":
    "490d179a2dd42d40b6c8ba64d8c9f4e16bda18bbbf7c0329e1098a477f99624b",
  "ai/arena.mjs":
    "042f663aace7f42acf5b08292309aa1d37a35d4e84a5a3cd653fbaa74014fabd",
};

test("the game's rules files are unmodified copies of v3.5.1", () => {
  for (const [file, hash] of Object.entries(PINNED)) {
    const data = readFileSync(new URL(`../game/${file}`, import.meta.url));
    assert.equal(createHash("sha256").update(data).digest("hex"), hash, file);
  }
});
