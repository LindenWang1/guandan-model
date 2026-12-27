"""The statistics behind the tables against cases with known answers."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
import stats  # noqa: E402

R = ROOT / "results/benchmark"


class Intervals(unittest.TestCase):
    def test_wilson_against_a_published_value(self):
        lo, hi = stats.wilson(8, 10)  # Brown, Cai and DasGupta's formula, worked separately
        self.assertAlmostEqual(lo, 0.4901625, places=6)
        self.assertAlmostEqual(hi, 0.9433178, places=6)

    def test_paired_difference_sign_and_size(self):
        a = {s: [True, True] for s in range(50)}
        b = {s: [True, s % 2 == 0] for s in range(50)}
        d = stats.paired_diff([a], [b], "t")
        self.assertAlmostEqual(d["points"], 0.25)
        self.assertTrue(0 < d["ci95"][0] < 0.25 < d["ci95"][1])
        self.assertAlmostEqual(stats.paired_diff([b], [a], "t")["points"], -0.25)

    def test_the_same_result_in_every_deal(self):
        won, lost = {s: [True, True] for s in range(50)}, {s: [False, False] for s in range(50)}
        self.assertEqual(stats.pooled_rate([won], "t")["pEven"], 0)  # as far from even as can be
        self.assertEqual(stats.paired_diff([won], [lost], "t")["p"], 0)
        self.assertEqual(stats.paired_diff([won], [won], "t")["p"], 1)
        even = {s: [True, False] for s in range(50)}
        self.assertEqual(stats.pooled_rate([even], "t")["pEven"], 1)

    def test_the_p_value_of_an_even_match(self):
        d = {s: [s % 5 < 3, s % 5 < 3] for s in range(100)}  # 60 of 100 deals, both matches alike
        self.assertAlmostEqual(stats.pooled_rate([d], "t")["pEven"], 0.0412, delta=0.006)

    def test_unfinished_deals_are_left_out(self):
        a = {1: [True, True], 2: [None, True], 3: [True, True]}
        b = {1: [False, False], 2: [False, False], 3: [False, False]}
        d = stats.paired_diff([a], [b], "t")
        self.assertEqual(d["deals"], 2)
        self.assertEqual(d["points"], 1.0)

    def test_the_same_opponent_twice_adds_no_evidence(self):
        rng = np.random.default_rng(0)
        a = {s: [bool(x) for x in rng.integers(0, 2, 2)] for s in range(400)}
        one, two = stats.pooled_rate([a], "one"), stats.pooled_rate([a, a], "two")
        width = lambda c: c["ci95"][1] - c["ci95"][0]
        self.assertAlmostEqual(width(one), width(two), delta=0.05 * width(one))

    def test_holm(self):
        np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_intervals_over_runs(self):
        m, lo, hi = stats.seed_interval([1, 2, 3])  # t(2) = 4.3027, se = 1 / sqrt(3)
        np.testing.assert_allclose([m, lo, hi], [2, 2 - 2.48414, 2 + 2.48414], atol=1e-4)
        d, lo, hi = stats.new_run_interval([4, 6], [1, 3])  # pooled variance 2, df 2
        np.testing.assert_allclose([d, hi - d], [3, 4.30265 * np.sqrt(2)], atol=1e-4)

    def test_a_published_number(self):
        read = lambda p: stats.deals(R / p)
        d = stats.paired_diff([read("step6/search-ai3.json")], [read("step6/network-ai3.json")], "x")
        self.assertAlmostEqual(d["points"], 0.145)


if __name__ == "__main__":
    unittest.main()
