"""Integration checks require a completed replay. Tests use only the sealed datasets."""

import json
import unittest

import pandas as pd

from fe_memory import race
from fe_memory.base import REPORT, digest, file_hash, read, verify_inputs
from fe_memory.retrieve import choose
from fe_memory.store import Store


@unittest.skipUnless(any(REPORT.glob("results-*.json")), "run audit for integration tests")
class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = race.catalog()
        cls.origin = race.home(cls.grid)
        cls.decisions = read(cls.origin / "sealed.json")
        cls.summary = next(
            x
            for x in (read(p) for p in REPORT.glob("results-*.json"))
            if x["spec"]["decisions"] == digest(cls.decisions)
        )

    def test_sources(self):
        verify_inputs()
        for p, h in self.summary["files"].items():
            self.assertEqual(file_hash(REPORT / p), h)

    def test_market_windows(self):
        for name, f in self.decisions["folds"].items():
            q = f["plans"]["loop"]["R1"]["rounds"][0]["query"]
            for k in self.grid["folds"][name]:
                self.assertLessEqual(self.grid["rows"][k]["end"], q["end"])
            self.assertLess(f["cut"] + 1, f["first"])

    def test_account_paid(self):
        for r in self.summary["efficiency"].values():
            self.assertEqual(
                r["charged"], dict(expressions=72, accounts=18, model_calls=0, tokens=0, micro_cny=0)
            )

    def test_rebuild_retrieval_from_sealed_pairs(self):
        store = Store(":memory:")
        for k, x in self.grid["rows"].items():
            store.put("comparison", k, race.project(x, self.decisions["uid"]))
        for fold in self.decisions["folds"].values():
            for mode in fold["plans"].values():
                for plan in mode.values():
                    for trial in plan["rounds"]:
                        store.put(
                            "comparison",
                            trial["id"],
                            race.project(trial["pair"] | {"id": trial["id"]}, self.decisions["uid"]),
                        )
        for fold in self.decisions["folds"].values():
            for plan in fold["plans"].values():
                for trial in plan["R1"]["rounds"]:
                    cards = list(store.visible(trial["query"]))
                    self.assertEqual(sorted(x["id"] for x in cards), trial["visible"])
                    rows = json.loads(json.dumps(trial["rows"]))
                    _, top = choose(rows, cards, "R1")
                    self.assertEqual(top["seat"], trial["seat"])
                    self.assertEqual(rows, trial["rows"])
                    for row in rows:
                        receipt = row["receipt"]
                        ids = receipt["support"] + receipt["counter"] + receipt["diagnostic"]
                        self.assertLessEqual(len(ids), 5)
                        self.assertTrue(set(ids) <= set(trial["visible"]))
                        if receipt["state"] == "conflict":
                            self.assertTrue(receipt["support"] and receipt["counter"])
        store.close()

    def test_repricing(self):
        x = pd.read_csv(REPORT / "daily.csv")
        self.assertTrue(((x.buy + x.sell - x.traded).abs() < 1e-10).all())
        fees = x.sell * 5 + (x.buy + x.sell) * 0.641
        self.assertTrue(((x.gross_bp - fees - x.after_public_bp).abs() < 1e-10).all())

    def test_historical_regression(self):
        self.assertEqual(self.summary["audit_pairs"], 54)
        self.assertEqual(self.summary["any_eligible"], 4)
        self.assertEqual(self.summary["efficiency"]["loop_R1"]["changed"], 3)
        self.assertEqual(self.summary["comparisons"]["loop_R1_dynamic"]["vs_R0"]["different_days"], 0)
        x = pd.read_csv(REPORT / "daily.csv")
        for policy in ("common", "dynamic"):
            a, b = [
                x[x.strategy == "loop_" + arm + "_" + policy].account.tolist() for arm in ("R0", "R1")
            ]
            self.assertEqual(a, b)
            self.assertEqual(len(a), 479)
