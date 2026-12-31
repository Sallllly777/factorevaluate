import unittest

import numpy as np
import pandas as pd
from archive_d4 import groups
from sizing import decide, lagged_scale
from value import forecast, training


def sample(key="k", **kwargs):
    return dict(
        dict(
            depth=3,
            train=0.0,
            review=0.0,
            direct=0.0,
            recent=0.0,
            vol=1.0,
            risk=0.0,
            turn=0.0,
            shift=0.0,
            coverage=1.0,
            op=2,
            state=1,
            family="A",
            key=key,
            series=[-1, 1] * 60,
            cap=0.35,
            veto="",
            slot=3,
            cluster=0,
            cost=1.0,
            y=3.0,
        ),
        **kwargs,
    )


def proposal(z, method="confirm", history=None, pool="LM", net=4.0):
    f = dict(last=0, n=25, p=0.6, net=net, fee=0.0, loss=10.0)
    return decide(
        dict(base=[], extras={}, candidates=[z], pool=pool, first=5),
        {z["key"]: f},
        history or [],
        method,
    )


class Profit(unittest.TestCase):
    def test_stagger(self):
        from execution_d2 import smooth
        from execution_d4 import fallback, stagger

        a = np.array([[1.0, -1.0], [0.6, -0.6], [0.5, -0.5], [0.0, 0.0]])
        mask = np.ones_like(a, dtype=bool)
        mask[1, 0] = False
        self.assertTrue(np.allclose(stagger(a, None, mask, 2)[0], smooth(a, a[0], mask)))
        for n in (2, 3, 5):
            y, tail = stagger(a[:2], None, mask[:2], n)
            z, _ = stagger(a[2:], tail, mask[2:], n)
            self.assertTrue(np.allclose(np.vstack((y, z)), stagger(a, None, mask, n)[0]))
            self.assertTrue(np.allclose(z[-1], 0))
        self.assertEqual(fallback([sample("p"), sample("q", veto="data")]), {"p": 0.35})

    def test_group(self):
        self.assertEqual(
            groups([sample(), sample(series=[1, -1] * 60), sample(series=[1, 1, -1, -1] * 30)]),
            [0, 0, 2],
        )

    def test_cut(self):
        rows = [
            dict(i=i, maturity=d, items={"a": sample("a"), "b": sample("b")}, paths={"WideE": ["a"]})
            for i, d in enumerate([2, 3, 4])
        ]
        r = dict(i=3, first=3)
        self.assertEqual([w for z, d, w in training(rows, r, "Wide", True)], [0.5, 0.5])
        self.assertEqual([w for z, d, w in training(rows, r, "Wide", False)], [1])

    def test_label_blind(self):
        past = [(sample(y=y), 1, 1) for y in (8, -5, 3)]
        a, b = forecast(past, [sample(), sample(y=-90, cost=40)], 2)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["net"], a["p"] * a["win"] - (1 - a["p"]) * a["loss"])
        self.assertAlmostEqual(a["net"], a["gross"] - a["fee"])
        with self.assertRaises(ValueError):
            forecast(past, [sample()], 1)

    def test_funding(self):
        prior = dict(key="k", maturity=4, pilot_live=1.0, held=True, y=3.0)
        for n, w in enumerate([0.075, 0.125, 0.175]):
            a, b = proposal(sample(), history=[prior] * n, pool="Wide", net=10)
            self.assertAlmostEqual(a["k"], w)
        with self.assertRaises(ValueError):
            proposal(sample(), history=[dict(prior, maturity=5)])
        self.assertFalse(proposal(sample(veto="dd"))[0])
        self.assertFalse(proposal(sample(veto="data|loss"))[0])
        self.assertFalse(proposal(sample(), pool="Wide", net=-2.0)[0])
        self.assertEqual(proposal(sample(), method="cap")[0], {"k": 0.35})

    def test_cost_risk(self):
        self.assertLess(
            proposal(sample(turn=0.1), "cost")[0]["k"], proposal(sample(turn=0.1), "risk")[0]["k"]
        )
        self.assertLess(
            proposal(sample(series=[-65, 65] * 60), "risk")[0]["k"], proposal(sample(), "ev")[0]["k"]
        )

    def test_vol_prefix(self):
        x = pd.DataFrame(
            dict(valuation=np.arange(2, 42), signal=np.arange(40), net_bp=[-120.0, 120.0] * 20)
        )
        a = lagged_scale(x)
        x.loc[22:, "net_bp"] = 1
        b = lagged_scale(x)
        self.assertEqual(a[24], b[24])
        self.assertLess(a[39][0], b[39][0])
        self.assertEqual(a[24][1], 23)
