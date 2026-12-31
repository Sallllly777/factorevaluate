import unittest

import numpy as np
import pandas as pd
from control55 import Router, diversify, risk_path
from lineage55 import collision, operation, vol_tree
from overlay55 import cap

from factor_evolution.search.generations.engine import STYLES


class Test55(unittest.TestCase):
    def test_known_rule(self):
        router = Router({"scale": lambda x: vol_tree({"tree": x})})
        for _ in range(3):
            self.assertEqual(router.resolve("X", "scale")["op"], "safe_div")
        self.assertIsNone(router.resolve("X", "context"))
        self.assertEqual([e["state"] for e in router.events], ["rule", "cached", "cached", "pending"])

    def test_duplicate(self):
        seen = {}
        self.assertIsNone(collision(seen, ("s1", "p1"), "a"))
        self.assertEqual(collision(seen, ("s1", "p2"), "b"), "a")
        self.assertEqual(collision(seen, ("s3", "p1"), "c"), "a")

    def test_diversity(self):
        r = {"new": "a", "stop": 80, "stats": {"a": dict(strong=True, score=5)}}
        exp = dict(seeds={"a": dict(family="v")}, ranks={k: r for k in range(5)})
        self.assertEqual([v["selected"] for v in diversify(exp).values()], ["a", "a", None, None, "a"])
        r["stats"]["a"]["strong"] = False
        self.assertFalse(any(v["selected"] for v in diversify(exp).values()))

    def test_causal_risk(self):
        x = pd.Series(np.random.default_rng(921).normal(size=300))
        z = risk_path(x)
        for i in [122, 153, 207, 254]:
            y = x.copy()
            y.iloc[i:] = -500
            pd.testing.assert_frame_equal(z.iloc[: i + 2], risk_path(y).iloc[: i + 2])
        self.assertTrue(z.Risk.between(0.25, 1).all())
        self.assertLessEqual(z.Risk.diff().abs().max(), 0.15000001)
        x.iloc[0] = np.nan
        with self.assertRaises(ValueError):
            risk_path(x)

    def test_repair(self):
        rng = np.random.default_rng(65)
        controls = {k: pd.DataFrame(rng.normal(size=(12, 35))) for k in STYLES}
        x = pd.DataFrame(rng.normal(size=(12, 35)))
        for op in ("joint", "four", "half", "decay5"):
            y = operation(x, controls, op)
            pd.testing.assert_frame_equal(
                y.iloc[:8], operation(x.iloc[:8], {k: g.iloc[:8] for k, g in controls.items()}, op)
            )
        with self.assertRaises(ValueError):
            operation(x, controls, "unknown")

    def test_target_limit(self):
        rng = np.random.default_rng(24)
        a, b = [pd.DataFrame(rng.normal(size=(120, 30))) for _ in range(2)]
        styles = {k: pd.DataFrame(rng.normal(size=a.shape)) for k in STYLES}
        w = cap(a, b, styles, 0.15)
        self.assertTrue((cap(a, a, styles, 0.15) == 1).all())
        for s in styles.values():
            y = a + (b - a).mul(w, axis=0)
            self.assertTrue(((y * s).sum(axis=1).abs() <= (a * s).sum(axis=1).abs() + 0.150001).all())
