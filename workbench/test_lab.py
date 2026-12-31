"""Regression tests for the portable evidence adapters. No external dependencies."""

import unittest
from unittest.mock import patch

from . import replay as r
from .portable import fingerprint


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.load_data()
        cls.config = r.read("workbench/config.json")

    def run_one(self, **kwargs):
        return r.replay(self.config | kwargs, self.data)

    def test_ledger(self):
        for sample, w, net, delta in [
            ("hs300", 10, 2302.92, 10.59),
            ("hs300", 25, 2655.90, 26.47),
            ("old400", 10, 84.49, -11.82),
            ("mid400", 10, -14.57, 40.29),
            ("tail400", 10, -75.24, 29.39),
        ]:
            d = self.run_one(sample=sample, weight=w)
            self.assertEqual((round(d["net"], 2), round(d["delta"], 2)), (net, delta))
            self.assertEqual(len(d["daily"]), 696 if sample == "hs300" else 358)

    def test_costs(self):
        for fee, total in [(0, 2845.19), (10, 1760.64), (15, 1218.37)]:
            self.assertEqual(round(self.run_one(fee=fee)["net"], 2), total)

    def test_daily_attribution(self):
        report = self.run_one()["attribution"]
        self.assertAlmostEqual(report["risk"]["delta"], 10.5863866344)
        self.assertEqual(report["risk"]["longest_underwater"], 96)
        self.assertEqual(report["risk"]["trough"], "2026-11-17")
        self.assertAlmostEqual(report["without_best"], -20.2649955327)
        self.assertEqual(round(report["components"]["execution_saving"], 2), -0.88)
        for d in report["daily"]:
            self.assertAlmostEqual(d["net"] - d["reference"], d["gross_delta"] + d["execution_saving"])
            self.assertAlmostEqual(
                d["delta"], d["one_vs_ref"] + d["second_slot"] + d["proposal"] + d["selection"]
            )

    def test_chain(self):
        d = self.run_one(experiment="5C.4")
        self.assertEqual(d["focus"]["operation"], "contrarian")
        self.assertEqual(d["focus"]["memory"][1]["source_period"], "24H1-04")
        no_history = self.run_one(experiment="5C.4", arm="L")
        self.assertEqual(no_history["focus"]["operation"], "decay15")
        self.assertFalse(no_history["focus"]["memory"])
        early = self.run_one(experiment="5C.4", lineage="24H2-06")
        self.assertEqual(early["chain"]["deploy"], "CN06/reverse")

    def test_source_dates(self):
        self.assertTrue(
            all(
                row["last"] < ctx["day"]
                for ctx in self.data["contexts"].values()
                for row in ctx["evidence"]
            )
        )
        self.assertEqual(len(self.data["decisions"]), 624)

    def test_future_injection(self):
        original = r.rows

        def inject(name):
            for idx, row in enumerate(original(name)):
                if name.endswith("retrieval.csv") and not idx:
                    row.update(source_period="25-12", source="CORD20/attenuate", current="False")
                yield row

        with patch.object(r, "rows", inject), self.assertRaisesRegex(ValueError, "unavailable memory"):
            r.lineage()

    def test_unknown_config(self):
        for patch_cfg in [
            {"sample": "all"},
            {"fee": 3},
            {"rep": "4"},
            {"token": "test"},
            {"lineage": "24H1-05", "arm": "L", "generation": 3},
            {"mode": "rule", "rep": "1"},
        ]:
            with self.assertRaises(ValueError):
                self.run_one(**patch_cfg)

    def test_identity(self):
        self.assertEqual(
            fingerprint(self.config), fingerprint(dict(reversed(list(self.config.items()))))
        )
        self.assertNotEqual(fingerprint(self.config), fingerprint(self.config | {"weight": 25}))

    def test_model_mapping(self):
        d = self.run_one(rep="0")["decisions"][0]
        self.assertEqual(d["offered"]["a"], d["selected"])
        self.assertEqual(d["source"], "model_a")
        self.assertEqual(round(self.run_one(policy="fast")["net"], 2), 2182.41)
