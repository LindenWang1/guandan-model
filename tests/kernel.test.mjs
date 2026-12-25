// The WebAssembly kernel gives exactly the JavaScript loop's scores.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { seeded } from "../game/ai/arena.mjs";
import { attachKernel } from "../agents/kernel/layer.mjs";
import { ACTION_DIM, STATE_DIM } from "../agents/features2.mjs";
import { qValues, qValuesBatch } from "../agents/neural.mjs";
import { loadNet2 } from "../agents/neural2.mjs";

const bits = (q) => Buffer.from(Float64Array.from(q).buffer).toString("hex");
const net = () => loadNet2(JSON.parse(readFileSync("models/match/ppo2.json", "utf8")));

function inputs(random, n) {
  const some = (size, share) =>
    Float32Array.from({ length: size }, () => (random() < share ? Math.fround(Math.floor(random() * 5) / 4) : 0));
  return [some(STATE_DIM, 0.2), Array.from({ length: n }, () => some(ACTION_DIM, 0.1))];
}

test("the kernel, the batched JavaScript loop and the plain loop agree to the last bit", () => {
  const withKernel = net(),
    withLoop = net();
  withLoop.kernel = withLoop.proposal.kernel = null; // the JavaScript loop
  const random = seeded(5);
  for (const n of [1, 2, 3, 7, 40, 200, 2]) {
    const [s, actions] = inputs(random, n);
    for (const [a, b] of [
      [withKernel, withLoop],
      [withKernel.proposal, withLoop.proposal],
    ]) {
      const q = qValuesBatch(a, s, actions);
      assert.ok(a.kernel, "WebAssembly SIMD is available in Node 22");
      assert.equal(bits(q), bits(qValuesBatch(b, s, actions)));
      assert.equal(bits(q), bits(qValues(b, s, actions)));
    }
  }
});

test("layers of odd sizes and inputs of every sparsity agree too", () => {
  const random = seeded(6);
  for (const dims of [[5, 3, 1], [8, 7, 6, 2], [1, 1], [13, 9, 4]])
    for (const share of [0, 0.3, 1]) {
      const layers = dims.slice(1).map((out, k) => ({
        in: dims[k],
        out,
        w: Float32Array.from({ length: dims[k] * out }, () => random() - 0.5),
        b: Float32Array.from({ length: out }, () => random() - 0.5),
      }));
      const n = 3,
        x = Float32Array.from({ length: n * dims[0] }, () => (random() < share ? random() - 0.3 : 0));
      const got = attachKernel(layers)((buf) => buf.set(x), n);
      const want = [];
      for (let a = 0; a < n; a++) {
        let v = x.slice(a * dims[0], (a + 1) * dims[0]);
        layers.forEach((L, k) => {
          const y = new Float32Array(L.out);
          for (let j = 0; j < L.out; j++) {
            let sum = L.b[j];
            for (let i = 0; i < L.in; i++) sum += L.w[j * L.in + i] * v[i];
            y[j] = k === layers.length - 1 || sum > 0 ? sum : 0;
          }
          v = y;
        });
        want.push(...v);
      }
      assert.deepEqual([...got], want);
    }
});
