import unittest
from collections import Counter

import numpy as np
import pandas as pd
from api_g import D, O, audit, decode, jobs, wire
from grammar_f import tree
from inputs_e import read
from policy_g import Gate, advantages, packets, shape, slate
from study_g import SAMPLES


class Governance(unittest.TestCase):
    def test_small_sample(self):
        self.assertEqual(Gate().step([[], [12, 13], []]), (0, "retain"))
        self.assertEqual(Gate().step([[], [15, -8, 3], []]), (0, "retain"))

    def test_promote_rollback_and_cooldown(self):
        g = Gate()
        good = [4, 6, 5]
        self.assertEqual(g.step([[], good, []]), (1, "promote"))
        self.assertEqual(g.step([[], good + [-2], []]), (1, "hold"))
        self.assertEqual(g.step([[], good + [-2, -1], []]), (0, "rollback"))
        for _ in range(2):
            self.assertEqual(g.step([[], [], good]), (0, "cooldown"))
        self.assertEqual(g.step([[], [], good]), (2, "promote"))
        self.assertEqual(g.step([[], [], good + [-8]]), (0, "rollback"))

    def test_no_same_day(self):
        h = dict(
            marks=[str(i) for i in range(10, 21)], reward=[[0] * 11, [3] * 10 + [-1000]], pick=[0, 1, 0]
        )
        self.assertEqual(advantages([h], "19")[1], [])
        self.assertEqual(advantages([h], "20")[1], [3.0])

    def test_safe_slate(self):
        self.assertEqual(slate("joint", 2, {}, Counter(), 1), slate("rule", 2, {}, Counter(), 1))
        for mode in ("joint", "llm", "explore"):
            self.assertEqual(slate(mode, 0, {}, Counter(), 1), [])
        self.assertEqual(shape(tree("lag(mean(r,5),20)")), shape(tree("lag(mean(r,30),40)")))

    def test_no_code(self):
        with self.assertRaises(ValueError):
            decode({}, dict(a="r[-1]", b="bad(r)"))
        a = decode({}, dict(a="mean(r,4)", b="bad(r)"))
        self.assertEqual(a, dict(a="mean(r,4)"))
        with self.assertRaises(ValueError):
            wire(dict(packets()[0], holdings=[1]))

    def test_archive(self):
        self.assertEqual(jobs(), packets())
        props, bill = audit()
        self.assertEqual(len(props), 45)
        self.assertLessEqual(float(bill["tariff_cny"]), 0.41)
        self.assertEqual(len(bill["balance"]), 1)

    def test_separation(self):
        with (
            np.load(D / "extra.npz", allow_pickle=False) as a,
            np.load(".local/discovery_v1/external.npz", allow_pickle=False) as b,
        ):
            self.assertEqual(len(set(a["names"]) | set(b["names"])), 1200)

    def test_coverage(self):
        d = pd.read_csv(O / "decisions.csv")
        self.assertTrue((d.known < d.day).all() and (d.used <= d.slots).all())
        self.assertTrue(d.groupby(["mode", "policy", "rep"]).size().eq(16).all())
        self.assertEqual(len(SAMPLES), 4)
        self.assertEqual(read(O / "run.json")["inputs"], __import__("freeze_f").sha(D / "picks.json"))

    def test_identical_clock(self):
        for s in SAMPLES:
            d = pd.read_csv(O / (s + "_daily.csv"))
            self.assertTrue(d.groupby("arm").size().eq(696 if s == "hs300" else 358).all())
            self.assertTrue(np.allclose(d.net_bp, d.gross_bp - 5 * d.traded, rtol=0, atol=1e-6))
