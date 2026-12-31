import sqlite3
import unittest
from decimal import Decimal
from unittest.mock import patch

import deepseek_local as live
from ledger import Book
from mock import demo, fixture, invoice, reply, timeout
from policy import conflict_veto, select, stability
from prefix import schedule
from protocol import ABSTAIN, SYNTHETIC, accrual, canonical, decision, parse, request, usage


def blocks(*values):
    return [dict(start=f"0{i}1", end=f"0{i}9", days=40, net=v) for i, v in enumerate(values, 1)]


def ok(_):
    return reply(canonical(fixture(SYNTHETIC)))


class Rules(unittest.TestCase):
    def test_direction(self):
        self.assertTrue(conflict_veto([0, 1, -1]))
        self.assertFalse(conflict_veto([0, -1, 0]))
        with self.assertRaises(ValueError):
            conflict_veto([True])

    def test_windows(self):
        search, windows = schedule(600)
        for a, b in windows:
            self.assertLess(search + 1, a)
            self.assertEqual(b - a, 40)
            search = b
        self.assertEqual(search, 600)

    def test_loo(self):
        self.assertFalse(stability(blocks(2, 1, -1), [])["pass_gate"])
        self.assertTrue(stability(blocks(2, 1, -0.5), [])["pass_gate"])
        self.assertFalse(stability(blocks(1, 2, 3), ["drawdown_bp"])["pass_gate"])
        self.assertFalse(stability(blocks(1, 1), [])["pass_gate"])
        self.assertFalse(stability(blocks(2, 2, 0, 0), [])["pass_gate"])
        b = blocks(2, 1, -0.5)
        b[2]["days"] = 100
        self.assertFalse(stability(b, [])["pass_gate"])

    def test_overlap(self):
        with self.assertRaises(ValueError):
            stability(blocks(1) * 3, [])

    def test_select(self):
        a = dict(
            accepted=True,
            id="a",
            anchor_gain=1,
            g=1,
            signs=[1, 0, -1],
            traded=0.2,
            stable=stability(blocks(1, 2, 3), []),
        )
        b = dict(a, id="b", traded=0.1, signs=[1], anchor_gain=0.1)
        c = dict(a, id="c", accepted=False, anchor_gain=2, signs=[])
        self.assertEqual(
            [select([a, b, c], p) for p in ("B0", "R1", "R2a", "R2b")], [None, "a", "b", "b"]
        )
        self.assertIsNone(select([a, c], "R2a"))
        self.assertIsNone(select([], "R2b"))


class Client(unittest.TestCase):
    def setUp(self):
        self.b = Book(":memory:", "mock", (3, 12000, 30000))
        self.addCleanup(self.b.close)

    def call(self, fn=ok, k="probe"):
        return self.b.call("demo", k, SYNTHETIC, fn)

    def test_no_keys(self):
        with (
            patch.object(live.sys.stdin, "isatty", return_value=False),
            patch.object(live.getpass, "getpass") as prompt,
        ):
            with self.assertRaises(RuntimeError):
                live.hidden()
            prompt.assert_not_called()
        with patch.object(live.http.client, "HTTPSConnection") as conn:
            with self.assertRaises(ValueError):
                live.send({}, "dummy")
            conn.assert_not_called()

    def test_transport(self):
        secret = "test-local-synthetic"
        with patch.object(live.http.client, "HTTPSConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = ok(None)[1].encode()
            row = self.call(lambda body: live.send(body, secret))
            conn.assert_called_once_with("api.deepseek.com", timeout=30)
            conn.return_value.close.assert_called_once()
            self.assertEqual(row["state"], "valid")
            self.assertNotIn(secret, "".join(self.b.db.iterdump()))
            response.read.return_value = secret.encode()
            with self.assertRaises(ValueError):
                live.send(request(SYNTHETIC), secret)

    def test_bad_response(self):
        for i, flag in enumerate(["length", "over_limit"]):
            obj = parse(ok(None)[1])
            obj["id"] = "case-" + str(i)
            if flag == "length":
                obj["choices"][0]["finish_reason"] = "length"
            else:
                obj["usage"].update(completion_tokens=500, total_tokens=580)
            row = self.call(lambda _, obj=obj: (200, canonical(obj)), str(i))
            self.assertEqual(row["state"], "invalid" if i == 0 else flag)
            self.assertEqual(row["decision"], ABSTAIN)

    def test_local_mock(self):
        self.assertTrue(demo()["batch_fixture_matched"])

    def test_replay_and_drift(self):
        self.assertEqual(self.call()["state"], "valid")
        self.assertTrue(self.call(timeout)["cached"])
        other = dict(SYNTHETIC, options=[dict(SYNTHETIC["options"][0], net=1)])
        with self.assertRaises(ValueError):
            self.b.call("demo", "probe", other, ok)

    def test_duplicate_provider_id(self):
        self.call()
        rec = self.call(k="two")
        self.assertTrue(rec["duplicate_id"])
        self.assertEqual(rec["decision"], ABSTAIN)

    def test_no_free_retries(self):
        rec = self.call(timeout)
        self.assertEqual(rec["state"], "unknown")
        self.assertTrue(self.call()["cached"])
        with self.assertRaises(ValueError):
            self.call(k="next")

    def test_limits(self):
        for limit in [(0, 9999, 10000), (1, 100, 10000), (1, 9999, 1)]:
            self.b.limits = limit
            with self.assertRaises(ValueError):
                self.call()

    def test_privacy(self):
        with self.assertRaises(ValueError):
            request(dict(SYNTHETIC, holdings="private"))
        self.call(lambda _: (403, "private"))
        self.assertNotIn("private", "".join(self.b.db.iterdump()))

    def test_event(self):
        rec = self.call()
        self.assertEqual(accrual(rec["usage"], "peak"), Decimal("0.0003102"))
        self.assertEqual(rec["decision"]["counter"], ["C1.W2"])
        self.assertEqual(ABSTAIN["counter"], [])
        obj = parse(ok(None)[1])
        with self.assertRaises(ValueError):
            usage(dict(obj["usage"], total_tokens=99))

    def test_invalid(self):
        a = fixture(SYNTHETIC)
        for bad in [
            dict(a, action="EDIT"),
            dict(a, target="C2"),
            dict(a, support=[]),
            dict(a, counter=["C1.W1"]),
            dict(a, code="x"),
        ]:
            with self.assertRaises(ValueError):
                decision(SYNTHETIC, bad)
        with self.assertRaises(ValueError):
            parse('{"a":1,"a":2}')
        self.assertEqual(decision(SYNTHETIC, dict(a, action="REPLACE"))["action"], "REPLACE")
        self.assertEqual(decision(SYNTHETIC, ABSTAIN), ABSTAIN)

    def test_reconcile(self):
        for i in range(3):
            self.call(lambda _, i=i: reply("", i), str(i))
        for field, x in [
            ("cash", "1"),
            ("provider", "deepseek"),
            ("ids", []),
            ("hit", 14),
            ("currency", "USD"),
            ("cash", "NaN"),
        ]:
            with self.assertRaises(ValueError):
                self.b.reconcile(dict(invoice(), **{field: x}))
        self.assertEqual(self.b.reconcile(invoice()), "0.001")
        with self.assertRaises(sqlite3.IntegrityError):
            self.b.reconcile(invoice())
