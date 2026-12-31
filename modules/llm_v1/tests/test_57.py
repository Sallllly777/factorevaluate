"""Offline tests with synthetic arrays. No market data or API required."""

import unittest

import numpy as np
import pandas as pd
from market57 import periods26
from policy57 import regimes, retrieve, select
from protocol import reserve
from report57 import paired


class Test57(unittest.TestCase):
    def test_regime_prefix(self):
        r = pd.DataFrame(np.random.default_rng(3).normal(size=(300, 8)))
        state = regimes(r, r.notna())
        r.iloc[241:] = -100
        self.assertTrue(regimes(r, r.notna()).iloc[:242].equals(state.iloc[:242]))

    def test_settlement_barrier(self):
        event = dict(maturity=60, op="reverse", family="f", state=2, train=2, review=-1, forward=-3)
        self.assertEqual(retrieve([event], 60, "reverse", "f", 2, True), (0.0, 0, -1))
        self.assertLess(
            retrieve([event], 61, "reverse", "f", 2, True)[0],
            retrieve([event], 61, "reverse", "f", 0, True)[0],
        )
        self.assertEqual(retrieve([event], 61, "neutral", "f", 2, True)[1], 0)

    def test_multifactor(self):
        rng = np.random.default_rng(6)

        def candidate(k):
            return dict(
                key=k,
                family=k,
                cap=0.29,
                series=rng.normal(size=120),
                robust=2.0,
                shift=0.0,
                prior=0.0,
                plain=0.0,
                veto="",
            )

        a = candidate("a")
        q = [
            a,
            dict(a, key="b", family="b", series=-a["series"]),
            dict(candidate("c"), family="a"),
            dict(candidate("d"), veto="dd"),
            candidate("e"),
            candidate("f"),
        ]
        out = select(q, "Mix")
        self.assertEqual([z["key"] for z in out], ["a", "e"])
        self.assertAlmostEqual(sum(z["weight"] for z in out), 0.5)
        self.assertFalse(select([dict(a, prior=-4)], "Memory"))
        self.assertEqual(len(select([dict(a, prior=-4)], "State")), 1)

    def test_windows(self):
        f = periods26(969, 1186)
        self.assertEqual(len(f), 12)
        self.assertEqual(
            [n for x in f.values() for n in range(x["first"], x["stop"])], list(range(969, 1186))
        )
        for x in f.values():
            self.assertEqual(x["search"] + 126, x["cut"])
            self.assertLess(x["cut"] + 1, x["first"])

    def test_ledger(self):
        x = pd.DataFrame(
            dict(
                period=["a", "a", "b", "b"],
                fold=["a"] * 4,
                traded=[1.0] * 4,
                gross_bp=[7.0, 8.0, 4.0, 5.0],
                net_bp=[2.0, 3.0, -1.0, 0.0],
            )
        )
        r = paired(x, x.assign(traded=0.0, gross_bp=0.0, net_bp=0.0))
        self.assertEqual(r["gross"] - r["cost"], r["delta"])
        self.assertEqual(r["without_best"], -1.0)

    def test_reservation(self):
        self.assertLessEqual(12 * reserve("replace")[1], 110000)
