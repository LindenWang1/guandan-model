// One dense layer for a batch of inputs, for qValuesBatch in agents/neural.mjs.
#include <wasm_simd128.h>
#define F64(p) wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(p))
__attribute__((export_name("layer")))
void layer(const float *x, float *y, const float *w, const float *b, double *acc,
           int n, int in, int out, int last) {
  for (int a = 0; a < n; a++, x += in, y += out) {
    for (int j = 0; j < out; j++) acc[j] = b[j];
    const float *r[4]; float v[4]; int k = 0, even = out & ~1;
    for (int i = 0; i <= in; i++) {
      if (i < in) {
        if (x[i] == 0.0f) continue;
        r[k] = w + (long)i * out; v[k++] = x[i];
        if (k < 4) continue;
      }
      if (k == 4) {
        const float *r0 = r[0], *r1 = r[1], *r2 = r[2], *r3 = r[3];
        v128_t v0 = wasm_f64x2_splat(v[0]), v1 = wasm_f64x2_splat(v[1]),
               v2 = wasm_f64x2_splat(v[2]), v3 = wasm_f64x2_splat(v[3]);
        for (int j = 0; j < even; j += 2) {
          v128_t s = wasm_v128_load(acc + j);
          s = wasm_f64x2_add(s, wasm_f64x2_mul(F64(r0 + j), v0));
          s = wasm_f64x2_add(s, wasm_f64x2_mul(F64(r1 + j), v1));
          s = wasm_f64x2_add(s, wasm_f64x2_mul(F64(r2 + j), v2));
          s = wasm_f64x2_add(s, wasm_f64x2_mul(F64(r3 + j), v3));
          wasm_v128_store(acc + j, s);
        }
        for (int j = even; j < out; j++)
          for (int m = 0; m < 4; m++) acc[j] += (double)r[m][j] * (double)v[m];
      } else
        for (int m = 0; m < k; m++) {
          v128_t vm = wasm_f64x2_splat(v[m]);
          for (int j = 0; j < even; j += 2)
            wasm_v128_store(acc + j, wasm_f64x2_add(wasm_v128_load(acc + j), wasm_f64x2_mul(F64(r[m] + j), vm)));
          for (int j = even; j < out; j++) acc[j] += (double)r[m][j] * (double)v[m];
        }
      k = 0;
    }
    for (int j = 0; j < out; j++) y[j] = last || acc[j] > 0 ? (float)acc[j] : 0.0f;
  }
}
