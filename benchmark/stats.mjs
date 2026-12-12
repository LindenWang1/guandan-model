// Confidence intervals for the benchmark's win rates.

// The Wilson score interval for k successes in n trials at the normal
// quantile z (1.96 for 95%). It stays inside [0, 1] and keeps a sensible
// width near 0 and 1, where the plain normal interval does not.
export function wilson(k, n, z = 1.96) {
  if (!Number.isInteger(k) || !Number.isInteger(n) || k < 0 || n < 0 || k > n)
    throw Error(`Bad counts ${k}/${n}`);
  if (n === 0) return { rate: null, low: 0, high: 1 };
  const p = k / n,
    z2 = z * z;
  const centre = (p + z2 / (2 * n)) / (1 + z2 / n);
  const half = (z / (1 + z2 / n)) * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n));
  return { rate: p, low: Math.max(0, centre - half), high: Math.min(1, centre + half) };
}
