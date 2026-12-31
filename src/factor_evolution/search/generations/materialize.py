"""Dynamic adjustment, price history and a hard prefix boundary at every materialization."""

from pathlib import Path

import pandas as pd

from ...data import store
from ...expression.derived import RECIPES, materialize
from ...expression.dynamic import dynamic_evaluate
from ...library.cn_fields import supplement
from ...library.hs300 import BANDS, CAP
from ...library.study import panel_hash
from ..contracts import canonical


class Market:
    def __init__(self, data):
        path = Path(".local/snapshots") / data["task"].snapshot
        self.raw = store.panels(path, ["open", "high", "low", "close", "volume", "amount"], "parquet")
        self.factors = store.factor_panel(path)
        self.cap, self.bands = pd.read_parquet(CAP), pd.read_parquet(BANDS)
        self.prefix = {}

    def inputs(self, stop):
        if stop not in self.prefix:
            raw = {k: x.iloc[:stop] for k, x in self.raw.items()}
            factors = self.factors.iloc[:stop]
            extra, _ = supplement(raw, factors, self.cap, self.bands)
            fields, _ = materialize(raw, factors, RECIPES)
            fields.update(extra)
            self.prefix[stop] = (fields, factors)
        return self.prefix[stop]


def evaluate(market, data, node, stop):
    task = data["task"]
    plan = task.compile(node["formula"])
    if plan.root.digest != node["id"] or plan.root.history != node["history"] or plan.stateful:
        raise ValueError("Unsupported child identity")
    fields, factors = market.inputs(stop)
    out = dynamic_evaluate({"child": plan}, fields, factors, eligible=data["raw"].iloc[:stop])
    mask = data["mask"].iloc[:stop]
    x = out.signals["child"]
    if not x.index.equals(mask.index) or not x.columns.equals(mask.columns):
        raise ValueError("Child axes")
    return canonical(x.where(mask).rank(axis=1, pct=True))


def ensure(market, bank, node):
    uid = node["id"]
    if uid not in bank.scores:
        bank.scores[uid] = evaluate(market, bank.data, node, bank.stop)
    return panel_hash(bank.scores[uid])
