// The dense-layer kernel of qValuesBatch (agents/neural.mjs), in WebAssembly.
//
// layer.c does what the JavaScript loop does, term by term: every sum is kept
// in double precision and adds the same products in the same order, and each
// output is rounded to single precision once. It skips inputs that are exactly
// 0 (most of them, after a ReLU), whose products change no sum. So its scores
// are identical to the last bit, and tests/kernel.test.mjs checks that they
// are; it is only faster. Where WebAssembly SIMD is missing, or with
// GUANDAN_KERNEL=js, attachKernel returns null and the JavaScript loop runs.
//
// The bytes below are built from layer.c by
//   clang --target=wasm32 -O3 -msimd128 -ffp-contract=off -fno-fast-math -nostdlib \
//     -Wl,--no-entry -Wl,--import-memory -Wl,--strip-all -o layer.wasm layer.c

const WASM =
  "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";

let compiled; // undefined: not tried yet; null: not available

function wasmModule() {
  if (compiled !== undefined) return compiled;
  compiled = null;
  if (typeof process !== "undefined" && process.env?.GUANDAN_KERNEL === "js") return null;
  try {
    const bytes =
      typeof Buffer !== "undefined" ? Buffer.from(WASM, "base64") : Uint8Array.from(atob(WASM), (c) => c.charCodeAt(0));
    compiled = new WebAssembly.Module(bytes);
  } catch {
    // no WebAssembly SIMD here
  }
  return compiled;
}

const PAGE = 65536;
const STACK = 2 * PAGE; // the module's own stack and data lie below this
const align = (x) => (x + 15) & ~15;

// layers: [{ in, out, w, b }], w row-major [out][in]. Returns null, or
// run(fill, n): fill(x) writes n rows of layers[0].in inputs into the
// Float32Array x, and run returns the last layer's n outputs.
export function attachKernel(layers) {
  const module = wasmModule();
  if (!module || !layers.length) return null;
  let top = STACK;
  const take = (bytes) => {
    const at = top;
    top = align(top + bytes);
    return at;
  };
  const at = layers.map((L) => ({ w: take(4 * L.in * L.out), b: take(4 * L.out) }));
  const width = Math.max(layers[0].in, ...layers.map((L) => L.out));
  const acc = take(8 * width);
  const base = top; // the two row buffers start here
  const memory = new WebAssembly.Memory({ initial: Math.ceil((base + 8 * width) / PAGE) });
  layers.forEach((L, k) => {
    const w = new Float32Array(memory.buffer, at[k].w, L.in * L.out);
    for (let j = 0; j < L.out; j++) for (let i = 0; i < L.in; i++) w[i * L.out + j] = L.w[j * L.in + i];
    new Float32Array(memory.buffer, at[k].b, L.out).set(L.b);
  });
  const { layer } = new WebAssembly.Instance(module, { env: { memory } }).exports;
  return (fill, n) => {
    const row = align(4 * n * width);
    const short = base + 2 * row - memory.buffer.byteLength;
    if (short > 0) memory.grow(Math.ceil(short / PAGE));
    let x = base,
      y = base + row;
    fill(new Float32Array(memory.buffer, x, n * layers[0].in));
    layers.forEach((L, k) => {
      layer(x, y, at[k].w, at[k].b, acc, n, L.in, L.out, k === layers.length - 1 ? 1 : 0);
      [x, y] = [y, x];
    });
    return new Float32Array(memory.buffer, x, n * layers[layers.length - 1].out);
  };
}
