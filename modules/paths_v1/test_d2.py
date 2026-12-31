"""Synthetic tests for causal controls. Never calls the paid endpoint."""

import unittest

import numpy as np
from compact_d2 import build, decode
from execution_d2 import smooth
from route_d2 import Move, Route, posterior
from wire_d2 import interpret


def packet():
    return dict(
        role="allocate",
        parents=[[i, [1], 3, 2.0, 1.0, 0.0, 0.0, 0.0, 2, 0.3] for i in range(1, 7)],
        history=[[0, 0] for i in range(8)],
    )


class Tests(unittest.TestCase):
    def test_caps(self):
        x = np.array([[0.5, -0.5, 0], [0, 0.2, -0.2], [0, 0, 0]])
        y = smooth(x, x[0], np.ones_like(x, dtype=bool))
        for sign in (1, -1):
            self.assertTrue(
                (np.maximum(y * sign, 0).sum(1) <= np.maximum(x * sign, 0).sum(1) + 1e-9).all()
            )
        self.assertTrue((y[-1] == 0).all())

    def test_exclusion(self):
        y = smooth(np.array([[0.0, 0.1]]), np.array([0.3, 0]), np.array([[False, True]]))
        self.assertEqual(y[0, 0], 0)

    def test_prefix(self):
        r = np.random.default_rng(12).normal(size=(20, 10))
        a = smooth(r, r[0], np.ones_like(r, dtype=bool))
        b = smooth(r[:10], r[0], np.ones_like(r[:10], dtype=bool))
        self.assertTrue(np.array_equal(a[:10], b))

    def test_fold(self):
        r = np.arange(21).reshape(7, 3) * 0.001
        flags = np.ones_like(r, dtype=bool)
        a = smooth(r, r[0], flags)
        b = smooth(r[3:], r[2], flags[3:])
        self.assertTrue(np.array_equal(a[3:], b))

    def test_legality(self):
        r = Route.__new__(Route)
        r.mode = "LLM"
        r.spent = ["A/decay5", "A/neutral"]
        r.seen = {"B/liquid"}
        for k, op, reason in [
            ("A", "innovation", "same_root"),
            ("B", "liquid", "cooldown"),
            ("A", "decay5", "invalid"),
            ("B/neutral", "neutral", "invalid"),
            ("B", "decay5", ""),
        ]:
            self.assertEqual(r.legal(Move(k, op, 0, 0)), reason)

    def test_bounded_history(self):
        x = dict(i=0, state=0, buffer_bp=200, parent_bp=10, marginal=100)
        self.assertGreater(posterior([x], 1, 0), posterior([x], 5, 0))
        self.assertEqual(posterior([], 1, 1), 0)

    def test_compact(self):
        p = packet()
        self.assertEqual(decode(p, {"id": 23145}), {"try": [2, 3], "continue": 1, "switch": [4, 5]})
        for i in range(1, 7):
            self.assertEqual(decode(p, {"id": i})["try"][0], i)

    def test_reject(self):
        for n in (False, "1", 0, 7, 11300, 81111, 1.0, 23899):
            with self.assertRaises(ValueError):
                decode(packet(), {"id": n})
        with self.assertRaises(ValueError):
            interpret(packet(), {"try": [1, 2], "continue": True, "switch": [2, 4]})

    def test_allowlist(self):
        p = packet()
        build(p)
        with self.assertRaises(ValueError):
            build(dict(p, text="not permitted"))
        p["parents"][0][1] = ["ticker"]
        with self.assertRaises(ValueError):
            build(p)
