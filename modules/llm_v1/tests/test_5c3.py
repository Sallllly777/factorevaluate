import unittest
from contextlib import closing
from decimal import Decimal
from unittest.mock import patch

from grammar53 import Editor, build, interpret, paths
from live53 import execute
from mock import reply
from protocol import canonical
from selection53 import pick, slate


class Test53(unittest.TestCase):
    def setUp(self):
        tree = ["cs_rank", ["ts_mean", "turnover", 10]]
        self.p = dict(
            role="edit",
            tree=tree,
            nodes={k: [v[0], v[1][0]] for k, v in paths(tree).items()},
            history=10,
            stats=[1, 2, 3],
            memory=[],
        )
        self.ans = dict(node="N1", expr=["mul", "X", ["ts_rank", "returns", 10]])

    def test_reject(self):
        for x in (
            ["import", "X"],
            ["ts_rank", "X", 15],
            ["neg", "next_return"],
            ["neg", ["neg", ["neg", "X"]]],
            ["neg", "B"],
        ):
            with self.assertRaises(ValueError):
                interpret(self.p, dict(node="N1", expr=x))
        with self.assertRaises(ValueError):
            build(dict(self.p, holdings=[]))
        self.assertEqual(interpret(self.p, self.ans), self.ans)

    def test_flat(self):
        p = dict(self.p, encoding="flat2")
        req = dict(node="N1", source="intraday_return", transform="ts_mean", days=10, combine="mul")
        self.assertEqual(
            interpret(p, req), dict(node="N1", expr=["mul", "X", ["ts_mean", "intraday_return", 10]])
        )
        with self.assertRaises(ValueError):
            interpret(p, dict(req, combine="direct"))
        with self.assertRaises(ValueError):
            interpret(p, dict(req, source="future_price"))
        with self.assertRaises(ValueError):
            interpret(p, dict(req, days=True))
        with self.assertRaises(ValueError):
            interpret(p, dict(req, node="N80"))

    def test_ledger(self):
        with (
            closing(Editor(":memory:", "deepseek", (48, 48 * 4768, 678912))) as book,
            patch("live53.balance", return_value=(Decimal(1), Decimal(0), Decimal(1))),
            patch(
                "live53.http", side_effect=[reply(canonical(self.ans), i) for i in range(48)]
            ) as client,
            patch("live53.time.sleep"),
            patch("live53.progress"),
        ):
            book.db.execute("CREATE TABLE batches(first,last,change)")
            execute(book, [dict(task=str(i) + ".L2", packet=self.p) for i in range(48)], "offline", 0)
            self.assertEqual(client.call_count, 48)
            self.assertEqual(
                book.db.execute("select count(*) from calls where status='valid'").fetchone()[0], 48
            )

    def test_policy(self):
        pool = [
            dict(
                id=str(i),
                seat=str(i),
                anchor_gain=5 - i,
                node=dict(family=i % 3),
                audit=dict(edge=1, median=i, series=[1, 0, i], veto=["margin"]),
            )
            for i in range(5)
        ]
        self.assertIsNone(pick(pool))
        self.assertEqual(len(set(r["node"]["family"] for r in slate(pool))), 3)
        pool[2]["audit"]["veto"] = []
        self.assertEqual(pick(pool), "2")
