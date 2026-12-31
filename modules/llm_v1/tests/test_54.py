import unittest
from contextlib import closing
from decimal import Decimal
from unittest.mock import patch

from live54 import execute
from menu54 import Editor, build, interpret
from mock import reply
from protocol import canonical


class Test54(unittest.TestCase):
    def setUp(self):
        self.p = dict(
            role="replace",
            tree=["ts_mean", "turnover", 5],
            stats=[1, 2, 3, 0.2],
            defect=[],
            options=[["N0", ["ts_decay_linear", "X", 5]]],
        )

    def test_closed(self):
        for z in [
            dict(self.p, date="secret"),
            dict(self.p, options=[["N0", ["ts_mean", "future", 5]]]),
            dict(self.p, stats=[1, 2, "x", 3]),
        ]:
            with self.assertRaises(ValueError):
                build(z)
        for z in [{"id": 0}, {"id": 2}, {"id": True}, {"id": 1, "expr": "x"}]:
            with self.assertRaises(ValueError):
                interpret(self.p, z)

    def test_budget(self):
        with (
            closing(Editor(":memory:", "deepseek", (72, 72 * 3384, 653184))) as book,
            patch("live54.balance", return_value=(Decimal(1), Decimal(0), Decimal(1))),
            patch(
                "live54.http", side_effect=[reply(canonical({"id": 1}), i) for i in range(72)]
            ) as client,
            patch("live54.time.sleep"),
            patch("live54.progress"),
        ):
            book.db.execute("CREATE TABLE batches(first,last,change)")
            tasks = [dict(task=str(i) + ".Fix", packet=self.p) for i in range(72)]
            execute(book, tasks, "fake", 0)
            self.assertEqual(72, client.call_count)
            self.assertEqual(
                72, book.db.execute("SELECT count(*) FROM calls WHERE status='valid'").fetchone()[0]
            )
            with self.assertRaises(ValueError):
                book.call("test", "73.Fix", self.p, client)
