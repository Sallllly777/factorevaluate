import unittest

import numpy as np
import pandas as pd
from hedge_e import complement
from inputs_e import rule, sequence
from rules_e import alternatives, clocks, route, select, ticket


class Recovery(unittest.TestCase):
    def dataset(self):
        dates = pd.date_range("2020-01-01", periods=302).strftime("%Y-%m-%d")
        return pd.DataFrame(dict(signal=dates[:-2], valuation=dates[2:], net_bp=[-2] * 150 + [6] * 150))

    def test_future(self):
        x = self.dataset()
        p = clocks(x)
        x.loc[127:, "net_bp"] = 500
        self.assertTrue(p.iloc[:130].equals(clocks(x).iloc[:130]))
        self.assertTrue((p.known < p.signal).all())

    def test_clock(self):
        z = clocks(self.dataset())
        self.assertTrue(z.fixed.iloc[121])
        self.assertFalse(z.fixed.iloc[122])
        self.assertTrue(z.adaptive.iloc[-1])
        self.assertTrue("stop" in set(z.switch))

    def test_duplicates(self):
        x = self.dataset()
        with self.assertRaises(ValueError):
            clocks(pd.concat([x, x]))

    def test_route(self):
        a = np.ones((3, 1))
        on = np.array([False, True, False])
        self.assertEqual(ticket(False, "select"), "reserve")
        self.assertEqual(ticket(True, "select"), "normal")
        self.assertEqual(ticket(False, "cash"), "normal")
        for mode, branch, vals in [
            ("idle", "reserve", [0, 2, 0]),
            ("select", "reserve", [0.25, 2, 0.25]),
            ("select", "normal", [0, 3, 0]),
        ]:
            self.assertTrue(np.allclose(route(3 * a, 2 * a, a, on, branch, mode)[:, 0], vals))

    def test_history(self):
        x = np.ones((120, 3)) * -1
        x[:40, 2] = 100
        self.assertEqual(select(x)[0], "cash")
        x[:80, 1] = 5
        self.assertEqual(select(x)[0], "reversal")
        with self.assertRaises(ValueError):
            select(x[1:])

    def test_complement(self):
        x = np.zeros((120, 3))
        x[:20, 1] = 1
        lag = np.full(120, np.nan)
        lag[:19] = -1
        self.assertEqual(complement(x, lag), "cash")
        lag[19] = -1
        self.assertEqual(complement(x, lag), "reversal")

    def test_g2(self):
        a, b = [sequence("V/decay5", edit) for edit in ["neutral", "reverse"]]
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[2].split("/")[-1], b[2].split("/")[-1])
        self.assertNotEqual(a[1], b[1])
        self.assertEqual(rule(dict(current=[0, 0, 0, 0], history=[], options=["neutral"])), "neutral")

    def test_scores(self):
        r = pd.DataFrame(np.random.default_rng(8).normal(size=(150, 120)))
        mask = r.notna()
        x = alternatives(r, mask)
        r.iloc[100:] = 99
        y = alternatives(r, mask)
        self.assertTrue(all(np.allclose(x[k][:100], y[k][:100], equal_nan=True) for k in x))
        self.assertTrue(np.allclose(x["momentum"][:105], y["momentum"][:105], equal_nan=True))
