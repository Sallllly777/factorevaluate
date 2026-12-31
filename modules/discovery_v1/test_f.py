import unittest

import numpy as np
import pandas as pd
from audit_f import audit
from grammar_f import D, build, tree
from inputs_e import read
from learn_f import compute, summarize, target
from resume_f import decode
from study_f import select


class Research(unittest.TestCase):
    def test_forbidden(self):
        for s in (
            "open(r)",
            "lag(r,-1)",
            "lag(r,61)",
            "r.__class__",
            "std(r,0)",
            "mean(r,2)+r",
            "f(r)",
            "r",
            "max(r,r)",
            "neg(" * 8 + "r" + ")" * 8,
        ):
            with self.assertRaises((ValueError, SyntaxError)):
                tree(s)

    def test_prefix(self):
        r = pd.DataFrame(np.random.default_rng(2026).normal(size=(200, 125)))
        mask = r.notna()
        for s in [
            "rank(div(mean(r,60),add(std(r,60),abs(mean(r,5)))))",
            "neg(min(lag(r,3),10))",
            "sub(max(r,5),mul(rank(r),r))",
        ]:
            u = target(s, r, mask)
            v = target(s, r.iloc[:145], mask.iloc[:145])
            self.assertTrue(np.allclose(u[:145], v))

    def test_safe_zero(self):
        x = pd.DataFrame(np.zeros((50, 100)))
        self.assertTrue(compute(tree("div(r,r)"), x, x.notna()).isna().all().all())

    def test_two_rows_partial(self):
        a = decode({}, dict(ideas=[[1, "rank(mean(r,20))"], [3, "bad(x)"]]))
        self.assertEqual(a["ideas"], [[1, "rank(mean(r,20))"]])
        with self.assertRaises(ValueError):
            decode({}, dict(ideas=[[1, "bad(r)"], [3, "bad(x)"]]))

    def test_packet(self):
        p = dict(role="replace", priority=0, memory=[], diag=[0.0] * 9, seed=1)
        build(p)
        with self.assertRaises(ValueError):
            build(dict(p, stock="dummy"))
        with self.assertRaises(ValueError):
            build(dict(p, diag=["text"] * 9))

    def test_cut(self):
        h = dict(
            marks=["2025-01-02", "2025-01-03"], reward=[[0, 0], [1, -500]], families=[1], pick=[0, 1, 0]
        )
        self.assertEqual(summarize([h], "2025-01-02")[0], [])
        mem, first, method, _ = summarize([h], "2025-01-03")
        self.assertEqual((mem, first, method), ([[1, 1, 1.0, 1.0]], 1, 1))
        self.assertEqual(summarize([h], "2025-01-04")[2], 0)

    def test_amendment(self):
        logs = read(D / "research.json")
        picks, dec, trials = select(logs)
        self.assertTrue((dec["known"] < dec.day).all())
        self.assertTrue(all(v[0] == "anchor" for v in picks[logs[0]["t"]].values()))
        self.assertLessEqual(trials.groupby(["t", "source"]).size().max(), 2)
        self.assertEqual(len(trials[trials.source != "rule"]), 57)

    def test_billing(self):
        bill = audit()
        self.assertEqual(bill["calls"], 47)
        self.assertLessEqual(float(bill["tariff_cny"]), 0.44)
        self.assertEqual(bill["pending"], 0)
