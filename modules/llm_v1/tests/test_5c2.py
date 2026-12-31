import unittest
from contextlib import closing
from decimal import Decimal
from unittest.mock import patch

from live52 import PROBE, StudyBook, balance, band, check_row, fees, invoke, measure
from lock52 import shortlist
from mock import fixture, reply
from prompts52 import build, interpret, packets, resolve
from protocol import ABSTAIN, canonical, reserve


def row(i):
    return dict(
        accepted=True,
        reasons=[],
        id=str(i),
        seat="seed" + str(i),
        action="weight",
        parameter=0.1,
        t="24H1-01",
        g=1,
        anchor_gain=0.1234567 * i,
        parent_gain=0.56789,
        train_traded=0.6,
        gross=0.0234567,
        signs=[1, -1, -1, -1, 1, 0],
        blocks=[dict(net=-1.2987654)] * 3,
        stable={"reasons": ["no_majority"]},
    )


class Study(unittest.TestCase):
    def test_slate(self):
        rows = [row(i) for i in range(1, 6)]
        rows.append(dict(row(5), anchor_gain=5, id="6"))
        self.assertEqual({r["id"] for r in shortlist(rows)}, {"6", "4", "3"})

    def test_history(self):
        rows = [row(i) for i in range(1, 4)]
        a, b = packets(rows, "24H1-01")
        c, d = packets(rows, "24H1-02")
        self.assertEqual((a, b), (d, c))
        for obj in (a, b):
            p = obj[1]
            text = canonical(build(p))
            self.assertNotIn("seed", text)
            self.assertNotIn("24H", text)
            r = interpret(p, fixture(p))
            self.assertEqual(r["action"], "KEEP")
            if obj[0] == "L0":
                self.assertNotIn("298765", text)
                self.assertEqual(r["support"], [])
                with self.assertRaises(ValueError):
                    interpret(p, dict(r, support=["C1.W1"]))
            else:
                self.assertEqual(len(r["counter"]), 3)
        self.assertEqual(
            resolve({"state": "valid", "decision": dict(r, action="REPLACE")}, rows, None), "1"
        )
        self.assertIsNone(resolve({"state": "valid", "decision": ABSTAIN}, rows, None))

    def test_validation(self):
        with self.assertRaises(ValueError):
            build(dict(PROBE, secret="no"))
        with self.assertRaises(ValueError):
            build(dict(PROBE, options=[dict(PROBE["options"][0], risk="no")]))
        with self.assertRaises(ValueError):
            build(dict(PROBE, options=[dict(PROBE["options"][0], review=["no"] * 3)]))

    def test_tariff(self):
        self.assertEqual(49 * reserve("replace")[1], 444528)
        self.assertEqual(band("2026-12-29T06:00:00+00:00"), "peak")
        self.assertEqual(band("2026-12-29T05:00:00+00:00"), "offpeak")
        d = tuple(map(Decimal, ("1", "0.2", "0.8")))
        after = tuple(map(Decimal, ("0.97", "0.19", "0.78")))
        m = measure(d, after, dict(pending=0, tariff_cny="0.03"))
        self.assertTrue(m["matches_tariff"])
        self.assertEqual(Decimal(m["cash_debit_cny"]), Decimal(".02"))
        self.assertFalse(measure(d, after, dict(pending=1, tariff_cny="0.03"))["matches_tariff"])

    def test_https(self):
        from live52 import http

        with patch("live52.HTTPSConnection") as make:
            resp = make.return_value.getresponse.return_value
            resp.status = 200
            resp.read.return_value = b"{}"
            for body in (None, build(PROBE)):
                self.assertEqual(http("dummy-test-only", body), (200, b"{}"))
            self.assertEqual(
                [x.args[:2] for x in make.return_value.request.call_args_list],
                [("GET", "/user/balance"), ("POST", "/chat/completions")],
            )

    def test_billing(self):
        with patch(
            "live52.http",
            return_value=(
                200,
                canonical(
                    dict(
                        is_available=True,
                        balance_infos=[
                            dict(
                                currency="CNY",
                                total_balance="1.0",
                                granted_balance=".2",
                                topped_up_balance=".8",
                            )
                        ],
                    )
                ),
            ),
        ):
            self.assertEqual(balance("synthetic")[0], Decimal("1"))

    def test_complete_batch(self):
        jobs = [dict(task="probe", packet=PROBE)]
        for i in range(24):
            jobs.extend(
                dict(task=str(i) + "." + arm, packet=p) for arm, p in packets([row(1)], "x-" + str(i))
            )
        answers = [reply(canonical(fixture(j["packet"])), i) for i, j in enumerate(jobs)]
        with (
            closing(StudyBook(":memory:", "deepseek", (49, 49 * 3384, 444528))) as book,
            patch("live52.balance", return_value=(Decimal(1), Decimal(0), Decimal(1))),
            patch("live52.http", side_effect=answers) as transport,
            patch("live52.progress"),
            patch("live52.time.sleep"),
        ):
            book.db.execute("CREATE TABLE batches(first,last,change,stamp)")
            invoke(jobs, "fake-probe", book)
            self.assertEqual(transport.call_count, 49)
            from protocol import parse

            rows = [parse(x[0]) for x in book.db.execute("SELECT receipt FROM calls ORDER BY rowid")]
            for r, j in zip(rows, jobs, strict=True):
                check_row(r, j)
            self.assertEqual(fees(rows)["by_arm"]["L1"]["valid"], 24)
            self.assertNotIn("fake-probe", "".join(book.db.iterdump()))
            with self.assertRaises(ValueError):
                book.call("other", "more", PROBE, lambda _: answers[0])
