"""Offline invariants. Use the same import paths as offline5d.py."""

import unittest

from policy5d import Policy, court, options, packet, prior, visible
from run5d import finish
from wire5d import build, interpret


def window(gain):
    return [
        dict(
            period=i,
            maturity=i + 2,
            net=gain,
            stress=gain,
            error=int(gain < 0),
            loss=max(-gain, 0),
            reuse_loss=0,
            lift=gain,
        )
        for i in range(4)
    ]


class Tests(unittest.TestCase):
    def test_cutoff(self):
        with self.assertRaises(ValueError):
            court(window(0), window(5), 4, False)
        self.assertEqual(len(visible(window(1), 4)), 2)

    def test_wait(self):
        t = window(2)
        t[-1]["net"] = -999
        self.assertEqual(court(window(0), t, 5, False)["verdict"], "promote")

    def test_stack(self):
        stack = [Policy()]
        a = options(stack[0])["explore"]
        out = {}
        finish("E", 1, stack, a, out, window(0), window(2), 5)
        self.assertEqual(stack, [Policy(), a])
        finish("E", 2, stack, Policy(), out, window(-10), window(1), 5)
        self.assertEqual((out["verdict"], stack), ("rollback", [Policy()]))

    def test_ties(self):
        self.assertEqual(court(window(0), window(0), 5, False)["verdict"], "reject")

    def test_gates(self):
        for key, value in [("stress", -6), ("error", 1), ("loss", 6), ("reuse_loss", 6)]:
            b = window(2)
            b[0][key] = value
            self.assertEqual(court(window(0), b, 5, False)["verdict"], "reject")
        b = window(30)
        b[0]["net"] = -36
        self.assertIn("tail", court(window(0), b, 5, False)["reason"])

    def test_memory(self):
        row = dict(i=0, state=1, child="a/x", parent_bp=5, buffer_bp=-20, marginal=-10, maturity=1)

        def score(t):
            return prior([row], "a/x", 1, Policy(), t, "edit")[0]

        self.assertLess(score(1), score(8))
        self.assertLess(score(8), 0)

    def test_bounds(self):
        for p in [Policy(), Policy(30, 0, 1, 0, 0), Policy(80, 3, 8, 15, 100)]:
            menu = options(p)
            self.assertNotIn(p, menu.values())
            self.assertTrue(all(abs(x.quality - p.quality) <= 10 for x in menu.values()))

    def test_wire(self):
        row = dict(window(0)[0], old=1, count=2, parent_bp=0, buffer_bp=0, missed=0, worst=0, reuse=0)
        p, t = packet(Policy(), [row, dict(row, period=1, maturity=3)], 3, [0] * 4)
        self.assertEqual(t, [0])
        with self.assertRaises(ValueError):
            build(dict(p, extra="text"))
        with self.assertRaises(ValueError):
            build(dict(p, episodes=[["ticker"] * 8]))
        for x in [True, 0, 7, "1", 1.0]:
            with self.assertRaises(ValueError):
                interpret(p, {"id": x})
        with self.assertRaises(ValueError):
            interpret(p, {"id": 1, "extra": 0})
