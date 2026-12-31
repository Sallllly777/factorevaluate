import unittest

import numpy as np
import pandas as pd
from allocator_d5 import choose_horizon, cohorts, estimate, fixed_book, hedge
from book_d5 import regress
from defense_d5 import switches
from edit_d5 import choose, transform
from execution_d4 import stagger
from guard_d5 import balanced


class TestHorizon(unittest.TestCase):
    def test_fixed_replay(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(42, 23))
        mask = x != 0
        for n in [3, 5, 8, 12]:
            a, tail = fixed_book(x[:15], None, mask[:15], n)
            b, _ = fixed_book(x[15:], tail, mask[15:], n)
            self.assertTrue(np.allclose(np.vstack([a, b]), stagger(x, None, mask, n)[0]))

    def test_expiry(self):
        z = np.array([[1.0, -1.0, 0.0, 0.0]] * 3 + [[0.0, 0.0, 1.0, -1.0]] * 5)
        m = np.ones_like(z, dtype=bool)
        x, q = cohorts(z[:3], None, m[:3], 3)
        y, _ = cohorts(z[3:], q, m[3:], 8)
        self.assertTrue(np.allclose(x, z[:3]))
        self.assertAlmostEqual(y[0, 0], 2 / 3)
        self.assertAlmostEqual(y[2, 0], 0)
        m[3, 0] = False
        y, _ = cohorts(z[3:], q, m[3:], 8)
        self.assertTrue(np.allclose(y[:, 0], 0))

    def test_clock(self):
        d = pd.DataFrame(
            dict(signal=np.arange(126), valuation=np.arange(126) + 2, net_bp=-np.ones(126))
        )
        x = switches(d)
        self.assertFalse(x.season.iloc[121])
        self.assertTrue(x.season.iloc[122])
        d.loc[120:, "net_bp"] = 500
        self.assertTrue(switches(d).season.iloc[122])
        self.assertFalse(switches(d).season.iloc[123])

    def test_income(self):
        x = np.ones((140, 5))
        self.assertEqual(choose_horizon(x, x > 0, x)[0], 5)
        self.assertEqual(estimate([], [[0] * 8] * 3), [0.0] * 3)

    def test_gates(self):
        d = dict(coverage=0.92, turn=0.01, risk=0.03, blocks=2, direct=0.5, veto="")
        for k, args in [
            ("support", dict(coverage=0.72)),
            ("style", dict(risk=0.1)),
            ("smooth", dict(turn=0.08)),
            ("relative", dict(blocks=1, direct=-2)),
            ("inherit", {}),
        ]:
            self.assertEqual(choose(dict(d, **args)), k)

    def test_prefix(self):
        x = pd.DataFrame(np.random.default_rng(42).random((30, 25)))
        mask = x > 0
        y = x.copy()
        y.iloc[:, 0] = np.nan
        ind = np.zeros(x.shape, int)
        s = np.zeros((*x.shape, 4))
        for op in ["support", "style", "relative", "smooth"]:
            a = transform(y, op, x, mask, ind, s)
            b = transform(y.iloc[:15], op, x.iloc[:15], mask.iloc[:15], ind[:15], s[:15])
            self.assertTrue(a.iloc[:15].equals(b))
            self.assertEqual(a.iloc[:, 0].notna().all(), op == "support")

    def test_risk(self):
        w = np.array([1.0, -0.1, -0.9, 0.0])
        for mode in ("industry", "beta", "both", "strength"):
            v = hedge(w, np.ones(4, bool), np.array([1, 1, 2, 2]), np.ones((4, 4)), mode, np.zeros(4))
            self.assertLessEqual(abs(v).sum(), 2.00001)
            self.assertAlmostEqual(v.sum(), 0.0)
        self.assertTrue(np.allclose(balanced(w, np.zeros(4)), 0))

    def test_attribution(self):
        rng = np.random.default_rng(501)
        n = 120
        w = rng.normal(size=n)
        r = rng.normal(size=n)
        dec = regress(w, r, w > -0.9, np.arange(n) % 12, rng.normal(size=(n, 4)))
        self.assertAlmostEqual(sum(dec.values()), w @ r)
