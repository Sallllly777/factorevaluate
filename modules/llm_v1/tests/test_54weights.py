import unittest

import numpy as np
import pandas as pd
from parents54 import diagnose
from weights54 import blend, weights


class WeightTest(unittest.TestCase):
    def test_causal(self):
        x = np.arange(20, dtype=float)
        review = np.ones(120)
        for k in range(len(x)):
            y = x.copy()
            y[k:] = -999
            self.assertEqual(weights(x, review)[: k + 2], weights(y, review)[: k + 2])
        self.assertEqual(
            [r["weight"] for r in weights(np.ones(20), review)], [0.25] * 6 + [0.5] * 5 + [1.0] * 9
        )
        self.assertEqual(
            [r["weight"] for r in weights([-2] + [200] * 9, review)], [0.25, 0.25] + [0.0] * 8
        )
        with self.assertRaises(ValueError):
            weights(x, review[:-1])

    def test_orders(self):
        a = pd.DataFrame([[1.0, -1.0], [0.5, -0.5]])
        self.assertTrue(blend(a, -a, 0.0).equals(a))
        self.assertTrue(blend(a, -a, 1.0).equals(-a))
        self.assertTrue(blend(a, -a, [0.0, 0.5]).equals(a.mul([1.0, 0.0], axis=0)))
        with self.assertRaises(ValueError):
            blend(a, -a, 1.2)
        with self.assertRaises(ValueError):
            blend(a, -a.iloc[::-1], 0.1)

    def test_parent(self):
        b = pd.DataFrame(
            dict(
                net_bp=np.tile([-1.0, 1.0], 60),
                traded=0.1,
                industry_l1=0.5,
                vol20_abs=0.2,
                beta60_abs=0.1,
            )
        )
        x = b.copy()
        x.net_bp += 1
        self.assertTrue(diagnose(b, x)["strong"])
        self.assertFalse(diagnose(x, b)["strong"])
        self.assertEqual(diagnose(b, x)["defect"][2], 1.0)
        x.traded += 1
        self.assertFalse(diagnose(b, x)["strong"])
