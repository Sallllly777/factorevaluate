import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from bank56 import lesson, transform
from evolution56 import choose, frontier
from menu56 import OPS, build

from factor_evolution.search.generations.engine import STYLES


class TestEvolution(unittest.TestCase):
    def test_history_wire(self):
        stat = dict(edge=1.0, risk=0.2, turn=0.5)
        b = SimpleNamespace(
            info=lambda k, n: stat,
            view=lambda k, n: pd.DataFrame(dict(net_bp=np.arange(125))),
            nodes={"A": {"family": "v"}},
        )
        r = lesson(b, "A", "A/neutral", 120)
        build(
            dict(
                role="replace",
                seed=["cs_rank", "turnover"],
                first="neutral",
                options=list(OPS[1:]),
                current=[0] * 7,
                history=[["neutral", r["effect"]]],
            )
        )

    def test_feedback(self):
        x = dict(broken=["vol20"])
        self.assertEqual(choose(x, [], []), "neutral")
        self.assertEqual(
            choose(x, ["neutral"], [dict(op="neutral", effect=[-3, 0.4, 0.1, 0])]), "liquid"
        )

    def test_elite_survives(self):
        a = dict(edge=2.0, recent=1.0, turn=0.1, risk=0.1, dd=50)
        b = dict(a, edge=1.0)
        c = dict(b, dd=20)
        self.assertEqual(frontier(dict(a=a, b=b, c=c)), ["a", "c"])

    def test_operators_causal(self):
        r = np.random.default_rng(203)
        x = pd.DataFrame(r.normal(size=(45, 30)))
        z = {k: pd.DataFrame(r.normal(size=x.shape)) for k in STYLES}
        for op in OPS:
            a = transform(x, op, z, x)
            b = transform(x.iloc[:30], op, {k: v.iloc[:30] for k, v in z.items()}, x.iloc[:30])
            self.assertTrue(a.iloc[:30].equals(b))
