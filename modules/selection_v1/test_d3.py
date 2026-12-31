"""Synthetic and frozen-data checks, no remote transport."""

import unittest
from copy import deepcopy
from types import SimpleNamespace

from fit_d3 import dataset, fit, walk
from live_d3 import decoded, stop
from portfolio_d3 import allocate, pred
from protocol_d3 import build, gate, interpret, permutations, probes
from study_d3 import ROOT, conditional, read


class Tests(unittest.TestCase):
    def test_permutation(self):
        for i in range(36):
            a, b = permutations(i)
            self.assertTrue(all(x != y for x, y in zip(a, b, strict=True)))
            ids = [1] * (6 + i * 2) + [a.index(2) + 1, b.index(2) + 1]
            self.assertEqual(decoded(ids, i), 3)
            ids[-1] = ids[-2]
            self.assertIsNone(decoded(ids, i))

    def test_gate(self):
        self.assertTrue(gate([1, 3, 2, 1, 3, 2]))
        self.assertFalse(gate([1] * 6))
        self.assertEqual(stop([1] * 6), "probe_failure")
        self.assertEqual(stop([None, None]), "invalid")
        self.assertEqual(stop([1, 3, 2, 1, 3, 2] + [2] * 6), "constant_id")

    def test_whitelist(self):
        p = probes()[0]
        with self.assertRaises(ValueError):
            build(dict(p, extra="ticker"))
        for x in (True, 0, 4, 1.0, "1"):
            with self.assertRaises(ValueError):
                interpret(p, dict(id=x))
        with self.assertRaises(ValueError):
            interpret(p, dict(id=1, text="a"))
        p["rows"][0][4] = "x"
        with self.assertRaises(ValueError):
            build(p)

    def test_packet(self):
        for p in probes():
            body = build(p)
            self.assertNotIn("23451", str(body))
            self.assertEqual(body["max_tokens"], 256)

    def test_maturity(self):
        data = [dict(pool="Wide", i=i, first=i * 10, maturity=i * 10 + 10) for i in range(3)]
        x = list(walk(data))
        self.assertEqual([len(p) for p, _ in x], [0, 0, 1])

    def test_no_label_features(self):
        past, r = list(walk(dataset()))[28]
        a = deepcopy(r["candidates"])
        for z in a:
            z["y"] = 9000
            z["cost"] = -9000
        self.assertEqual(fit(past, a), fit(past, r["candidates"]))

    def test_allocation_blind(self):
        fc = pred()
        for r in dataset():
            changed = deepcopy(r)
            for z in changed["candidates"]:
                z["y"] = 1e12
                z["cost"] = 1e12
            self.assertEqual(allocate(r, "scale", fc, []), allocate(changed, "scale", fc, []))

    def test_repeats(self):
        curr = ["a", "b", "c/neutral"]
        eng = SimpleNamespace(
            folds={"t": dict(first=3)}, pack=SimpleNamespace(state=SimpleNamespace(iloc={3: 1}))
        )
        lane = SimpleNamespace(queue=[curr], evidence=[dict(child="c/neutral", maturity=3, parent="c")])
        self.assertEqual(conditional(eng, "t", lane, curr)[1], "await_settlement")
        lane.evidence[0].update(maturity=2, marginal=1)
        self.assertEqual(conditional(eng, "t", lane, curr)[1], "profitable")

    def test_frozen_decisions(self):
        d = read(ROOT / "controls.json")["decisions"]
        self.assertTrue(all(x["latest"] < x["first"] and x["asof"] < x["first"] for x in d))

    def test_confirmation(self):
        r = next(
            x
            for x in dataset()
            if x["pool"] == "Conditional" and x["i"] > 6 and not x["candidates"][0]["veto"]
        )
        r["base"] = []
        z = r["candidates"][0]
        z.update(cap=0.35, veto="")
        fc = pred()
        fc[r["pool"], r["t"], z["key"]].update(prob=0.99, expected=10, loss=0)
        a, trace = allocate(r, "model", fc, [], 1)
        b, _ = allocate(r, "model", fc, [dict(key=z["key"], held=True, y=4, pilot_live=1)], 1)
        self.assertGreater(b[z["key"]], a[z["key"]])
