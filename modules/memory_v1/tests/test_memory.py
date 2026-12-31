import sqlite3
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from fe_memory.base import CFG
from fe_memory.costs import reconcile_model, reprice
from fe_memory.history import blocks
from fe_memory.retrieve import choose, clusters, retrieve
from fe_memory.store import Store, classify, diff


def case(n=1, sign=1, **kw):
    day = f"2023-01-{n:02d}"
    return (
        dict(
            id=str(n),
            start=day,
            end=day,
            arm="shared",
            task="grid",
            g=0,
            use="replay",
            protocol="x",
            parent="p",
            family="risk",
            cost_bp=5,
            market="CN",
            sealed=False,
            inferred=False,
            contract="v1",
            parameter=0.05,
            action="weight",
            seat="A",
            parent_gain=sign,
            anchor_gain=sign,
            accepted=sign == 1,
            risky=False,
            turn=0.2,
        )
        | kw
    )


def candidate(seat="A", risk=False, ic=0):
    return dict(
        seat=seat,
        parent="p" if seat == "A" else "other",
        family="risk",
        parameter=0.05,
        action="weight",
        screen=dict(risky=risk, delta_ic=ic, turn=0.2),
    )


class Archive(unittest.TestCase):
    def setUp(self):
        self.s = Store(":memory:")
        self.q = dict(
            arm="R1",
            mode="loop",
            contract="v1",
            g=2,
            end="2023-01-20",
            allowed=[str(i) for i in range(1, 20)],
        )

    def tearDown(self):
        self.s.close()

    def add(self, *rows):
        for x in rows:
            self.s.put("comparison", x["id"], x)

    def cards(self):
        return list(self.s.visible(self.q))

    def test_permissions(self):
        self.add(
            case(),
            case(2, market="US"),
            case(3, cost_bp=10),
            case(4, use="review"),
            case(5, inferred=True),
            case(6, sealed=True),
            case(7, evaluated=False),
            case(8, contract="old"),
            case(9, task="loop", arm="R0"),
            case(10, protocol=None),
            case(11, task="pool", arm="R1"),
            case(12, end=None),
            case(13, arm="other"),
            case(20),
            case(21),
        )
        self.assertEqual([case()], self.cards())

    def test_same_fold_previous_only(self):
        self.add(*(case(i, task="loop", arm="R1", g=i, end=self.q["end"]) for i in (1, 2, 3)))
        self.assertEqual([x["g"] for x in self.cards()], [1])

    def test_empty_start(self):
        self.add(case())
        self.q["arm"] = "cold"
        self.assertFalse(self.cards())

    def test_transaction_time(self):
        from unittest.mock import patch

        with patch("fe_memory.store.now", return_value="2024-02-01T00:00:00+00:00"):
            self.add(case())
            self.assertFalse(list(self.s.visible(self.q, "2024-01-31T23:59:59+00:00")))
            self.assertEqual(list(self.s.visible(self.q, "2024-02-01T00:00:00+00:00")), [case()])

    def test_future_append(self):
        self.add(case(), case(2))
        before = retrieve(self.cards(), candidate())
        self.add(case(3, -1, end="2024-01-01"))
        self.assertEqual(before, retrieve(self.cards(), candidate()))

    def test_retire_chain(self):
        self.add(case(), case(2, sources=["1"]), case(3, sources=["2"]))
        self.s.retire("1", "bad source")
        self.assertFalse(self.cards())

    def test_conflicting_insert(self):
        self.add(case(), case())
        self.assertEqual(len(self.cards()), 1)
        with self.assertRaises(ValueError):
            self.add(case(1, -1))

    def test_immutable(self):
        self.add(case())
        with self.assertRaises(sqlite3.IntegrityError):
            self.s.db.execute("DELETE FROM comparison")

    def test_rebuild(self):
        self.add(case(), case(2), case(3, -1))
        rows = list(self.s.rows("comparison"))
        other = Store(":memory:")
        for k, x in reversed(rows):
            other.put("comparison", k, x)
        self.assertEqual(list(other.visible(self.q)), self.cards())
        other.close()

    def test_recovery(self):
        self.add(case())
        self.s.db.commit()
        self.add(case(2))
        self.s.db.rollback()
        self.add(case(), case(2))
        self.assertEqual(self.s.verify()["comparison"], 2)


class Retrieval(unittest.TestCase):
    def test_standard_queries(self):
        examples = [
            ([], [], [], "cold_start"),
            ([case(1, family="candle")], [], [], "cold_start"),
            ([case(1, parent="other")], [], [], "diagnostic_only"),
            ([case(1, parameter=0.1)], [], [], "diagnostic_only"),
            ([case(1)], ["1"], [], "insufficient"),
            ([case(1), case(2)], ["2", "1"], [], "local_support"),
            ([case(1, -1), case(2, -1)], [], ["2", "1"], "local_support"),
            ([case(1), case(2, -1)], ["1"], ["2"], "conflict"),
            (
                [case(1), case(2), case(3), case(4), case(5, -1), case(6, -1), case(7, -1)],
                ["4", "3", "2"],
                ["7", "6"],
                "conflict",
            ),
        ]
        for rows, pos, neg, state in examples:
            out = retrieve(rows, candidate())
            self.assertEqual((out["support"], out["counter"], out["state"]), (pos, neg, state))

    def test_two_votes_and_neutral(self):
        cases = [case(1, -1), case(2, -1), case(3, 0)]
        self.assertEqual(retrieve(cases, candidate())["level"], -1)
        self.assertEqual(retrieve(cases, candidate(), True)["level"], 0)

    def test_no_double_count(self):
        rows = [case(1, end="2023-01-04"), case(3, end="2023-01-08"), case(8)]
        self.assertEqual(len(clusters(rows)), 1)
        self.assertEqual(retrieve(rows, candidate())["level"], 0)

    def test_risk_first(self):
        _, top = choose([candidate(risk=True), candidate("B")], [case(), case(2)], "R1")
        self.assertEqual(top["seat"], "B")

    def test_rerank(self):
        ref, top = choose([candidate(), candidate("B", ic=0.01)], [case(), case(2)], "R1")
        self.assertEqual((ref["seat"], top["seat"]), ("B", "A"))

    def test_blocks(self):
        times = list(blocks(670))
        self.assertTrue(all(b + 1 < c for (_, b), (c, _) in zip(times, times[1:], strict=False)))
        self.assertTrue(times[-1][1] <= 670)

    def test_no_unevaluated_loss(self):
        self.assertEqual(classify(dict(evaluated=False, status="unfunded")), ["unfunded"])

    def test_repair(self):
        self.assertIn(
            "repair_only",
            classify(dict(accepted=False, parent_gain=1, anchor_gain=-1, gross=2, cost=1, reasons=[])),
        )

    def test_compound_edit(self):
        old = {"op": "rank", "args": [1, 2]}
        self.assertEqual(len(diff(old, dict(old, args=[3, 4]))), 2)


class Costs(unittest.TestCase):
    def test_tax_and_conversion(self):
        days = pd.date_range("2024-06-03", periods=4)
        market = SimpleNamespace(
            days=days, names=pd.Index(["a", "b"]), growth=np.ones((4, 2)), exchanges={2: [(0, 1, 1.0)]}
        )
        pos = pd.DataFrame([[1.0, 0.0], [0.0, 0.5]], index=days[:2], columns=market.names)
        daily = pd.DataFrame(
            dict(
                entry=days[1:3],
                valuation=days[2:],
                traded=[1.0, 0.5],
                gross_bp=[0.0, 0.0],
                net_bp=[-5.0, -2.5],
            ),
            index=days[:2],
        )
        x = reprice(pos, daily, market)
        self.assertEqual(list(x.stamp_sell_bp), [0, 2.5])
        self.assertAlmostEqual(x.public_bp.iloc[0], 0.641)
        self.assertAlmostEqual(x.public_bp.iloc[1], 2.8205)
        with self.assertRaises(ValueError):
            reprice(pos, daily.assign(traded=2.0), market)

    def test_billing(self):
        row = dict(
            request_id="a",
            bill_ref="fixture",
            provider="fixture",
            model="fixture",
            status="settled",
            currency="CNY",
            paid_cny="0.1250",
            billed_at="fixture",
        )
        self.assertEqual(reconcile_model(["a"], [row]), "0.1250")
        self.assertEqual(reconcile_model([], []), "0")
        for calls in ([], [row, row], [dict(row, status="estimated")], [dict(row, currency="USD")]):
            with self.assertRaises(ValueError):
                reconcile_model(["a"], calls)

    def test_zero_model_limits(self):
        self.assertEqual(CFG["budget"]["model_calls"], 0)
