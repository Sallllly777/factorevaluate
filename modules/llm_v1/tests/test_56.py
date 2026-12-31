import unittest
from contextlib import closing
from decimal import Decimal
from unittest.mock import patch

from live56 import execute
from menu56 import OPS, Editor, build, interpret
from mock import reply
from protocol import canonical
from study56 import recall


class Test56(unittest.TestCase):
    def setUp(self):
        self.p = dict(
            role="replace",
            seed=["cs_rank", "turnover"],
            first=OPS[0],
            options=list(OPS[1:]),
            current=[0] * 7,
            history=[],
        )

    def test_schema(self):
        build(self.p)
        for x in (
            dict(self.p, code="XYZ"),
            dict(self.p, seed=["cs_rank", "future"]),
            dict(self.p, history=[["reverse", [0, 0, 0, "abc"]]]),
        ):
            with self.assertRaises(ValueError):
                build(x)
        for x in (True, -1, 0, 8, "1"):
            with self.assertRaises(ValueError):
                interpret(self.p, {"id": x})

    def test_temporal(self):
        rows = [dict(source="a", family="f", cut=i, child="b") for i in range(4)]
        self.assertEqual(recall(rows, "a", "f", 2), [rows[1]])

    def test_cap(self):
        with (
            closing(Editor(":memory:", "deepseek", (48, 48 * 3384, 435456))) as b,
            patch("live56.balance", return_value=(Decimal(1), Decimal(0), Decimal(1))),
            patch(
                "live56.http", side_effect=[reply(canonical({"id": 3}), i) for i in range(48)]
            ) as http,
            patch("live56.time.sleep"),
            patch("live56.progress"),
        ):
            b.db.execute("CREATE TABLE batches(first,last,change)")
            tasks = [dict(task=str(i) + ".L", packet=self.p) for i in range(48)]
            execute(b, tasks, "fake", 0)
            self.assertEqual(http.call_count, 48)
            self.assertEqual(
                b.db.execute("SELECT count(*) FROM calls WHERE status='valid'").fetchone()[0], 48
            )
            with self.assertRaises(ValueError):
                b.call("test", "49.L", self.p, http)
