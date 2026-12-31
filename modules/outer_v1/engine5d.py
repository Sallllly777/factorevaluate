"""Causal transforms and exact opening inventory transitions. No decision logic here."""

from pathlib import Path

import numpy as np
import pandas as pd
from bank56 import ROOT as EARLY
from bank56 import Bank
from fe_memory.base import check, digest, file_hash, read
from market57 import ROOT as LATE
from panel5d import BASE, PREV, load
from policy57 import score

from factor_evolution.evaluation.replay import rebalance
from factor_evolution.search.contracts import START


def records(sample):
    src = EARLY if sample == "dev" else LATE
    saved = read(src / "selection.json")
    check(saved["digest"] == digest(saved["plans"]))
    return saved["plans"]


class Engine:
    def __init__(self, sample):
        pack = self.pack = load(sample)
        self.folds = pack.meta["folds"]
        self.sample = sample
        self.bank = Bank(
            pack.data, pack.p, pack, pack.meta["seeds"], min(f["search"] for f in self.folds.values())
        )
        self.m = pack.data["market"]
        self.size = pack.data["size"].to_numpy()
        self.trend = pack.trend.to_numpy()
        self.buy, self.sell = pack.data["permits"]
        self.cached = (
            BASE / sample / "paths" / digest([pack.meta["sha"], file_hash(Path(__file__))])[:14]
        )
        self.cached.mkdir(exist_ok=True, parents=True)
        self.empty = np.zeros(len(self.m.names))
        self.baseline = records(sample)
        self.prices = {}
        self.eval = {}
        self.stats = {}
        self.memo = {}

    def get(self, key):
        if key not in self.bank.days:
            if "/" in key:
                self.get(key.rsplit("/", 1)[0])
            self.bank.get(key)
            self.bank.signature.pop(key, None)
        return self.bank.days[key]

    def account(self, t, key):
        if (t, key) not in self.eval:
            self.eval[t, key] = self.play(t, self.target(t, key), self.empty)["net"].sum()
        return float(self.eval[t, key])

    def getscore(self, t, k):
        if (t, k) not in self.stats:
            self.get(k)
            f = self.folds[t]
            z = score(self.bank, k, f, self.pack.state, [])
            parent = k.rsplit("/", 1)[0]
            diff = np.concatenate(
                [
                    (self.get(k).net_bp - self.get(parent).net_bp)
                    .iloc[a - START : b - START]
                    .to_numpy()
                    for a, b in f["review"]
                ]
            )
            z.update(
                parent_review=float(diff.mean()),
                parent_blocks=int((diff.reshape(3, 40).mean(axis=1) > 0).sum()),
            )
            self.stats[t, k] = z
        return self.stats[t, k]

    def target(self, t, key):
        f = self.folds[t]
        cut, start, end = self.pack.meta["cal"][f["fold"]]
        if (f["fold"], key) not in self.prices:
            file = self.cached / (f["fold"] + "-" + digest(key) + ".npz")
            if not file.exists():
                self.get(key)
                node = self.bank.nodes[key]
                p = self.pack.p
                o = p.execute(node, cut, start, "dynamic", 0.05)[0].iloc[start:end].to_numpy()
                if node:
                    p.targets.pop(node["plan_id"], None)
                check(np.isfinite(o).all())
                temp = file.with_suffix(".pending.npz")
                np.savez_compressed(temp, orders=o)
                temp.replace(file)
            with np.load(file, allow_pickle=False) as obj:
                vals = obj["orders"]
            check(vals.shape == (end - start, len(self.empty)))
            self.prices[f["fold"], key] = vals
        return self.prices[f["fold"], key][f["first"] - start : f["stop"] - start]

    def orders(self, t, parts, trend=True):
        f = self.folds[t]
        total = sum(w for _, w in parts)
        check(0 <= total <= 1 + 1e-8 and all(w > 0 for _, w in parts))
        o = self.target(t, "B0") * (1 - total)
        for k, w in parts:
            o += self.target(t, k) * w
        if trend:
            o *= self.trend[f["first"] : f["stop"], None]
        return o

    def play(self, t, orders, before):
        f = self.folds[t]
        a, b = f["first"], f["stop"]
        check(len(orders) == b - a and np.isfinite(orders).all())
        rows = []
        for i, z in enumerate(orders, start=a):
            d = i + 1
            target = np.where(self.m.st[d], 0.0, z)
            pos, up, down = rebalance(before, target, self.buy[d], self.sell[d])
            traded = abs(pos - before).sum()
            check(np.isfinite(self.size[i, pos != 0]).all(), "missing held exposure")
            close = pos * self.m.growth[d + 1]
            for src, dest, mul in self.m.exchanges.get(d + 1, []):
                close[dest] += pos[src] * mul
                close[src] = 0
            gross = (close - pos).sum() * 10000
            rows.append((gross, traded, gross - 5 * traded, up.sum(), down.sum(), abs(pos).sum()))
            before = close
        x = np.array(rows)
        return dict(
            gross=x[:, 0],
            traded=x[:, 1],
            net=x[:, 2],
            up=x[:, 3],
            down=x[:, 4],
            gross_position=x[:, 5],
            end=before,
        )


def archived(sample):
    folder = PREV / sample
    for name, v in read(folder / "manifest.json")["files"].items():
        check(file_hash(folder / name) == v)
    choices = pd.read_csv(folder / "choices.csv", keep_default_na=False)
    return {
        (r.period, r.arm): list(zip(r.keys.split("|"), map(float, r.weights.split("|")), strict=True))
        if r.keys
        else []
        for r in choices[choices.method == "Mix"].itertuples()
    }


def warm():
    for sample in ("dev", "test"):
        eng = Engine(sample)
        z = archived(sample)
        prior = pd.read_csv(PREV / sample / "daily.csv")
        prev = {}
        for t, f in eng.folds.items():
            for arm in ("R", "RM", "LM"):
                rec = eng.baseline[t][arm]
                current = list(rec["stats"])
                eng.getscore(t, current[0])
                for name, parts in [
                    ("Mix_" + arm + "_Trend", z[t, arm]),
                    ("Terminal_" + arm + "_Trend", [(current[-1], 1.0)]),
                    ("BufferTrend", []),
                ]:
                    if name == "BufferTrend" and arm != "R":
                        continue
                    y = eng.play(t, eng.orders(t, parts), prev.get((f["fold"], name), eng.empty))
                    prev[f["fold"], name] = y["end"]
                    saved = prior[(prior.period == t) & (prior.arm == name)]
                    check(
                        np.allclose(y["net"], saved.net_bp, rtol=0, atol=1e-7),
                        "prior drift " + t + name,
                    )
            print("verified", t, flush=True)
        del eng


if __name__ == "__main__":
    warm()
