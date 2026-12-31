"""A host-only simulator. Training plans are evaluated on [start, stop)."""

from time import perf_counter

import pandas as pd

from ..evaluation.incremental import Account, compare, simulate
from ..expression.contracts import digest
from ..expression.research import file_hash
from ..library.hs300 import read, write
from ..library.portfolios import plan_id, render
from ..library.study import persist
from .contracts import canonical


def contrast(a, b, context):
    def account(x):
        return Account(x, None, [], [], context)

    return compare(account(a), account(b))


class Bank:
    """Physical accounts shared across roles. Budget charges remain per logical request."""

    def __init__(self, data, root, context, start, stop):
        self.data = data
        self.mask = canonical(data["mask"].iloc[:stop])
        self.scores = {data["ids"][k]: canonical(v.iloc[:stop]) for k, v in data["scores"].items()}
        self.root = root
        self.context = digest([context, start, stop])
        self.start, self.stop = start, stop
        self.cache = {}
        self.files = {}
        self.created = 0
        self.seconds = 0.0

    def key(self, plan):
        return plan_id(plan) if plan else "base"

    def compute(self, plan):
        key = self.key(plan)
        if key in self.cache:
            return self.cache[key]
        folder = self.root / key[:20]
        path = folder / "meta.json"
        if not path.exists():
            started = perf_counter()
            x = (
                render(plan, self.scores, self.mask)
                if plan
                else self.data["scores"]["cap02"].iloc[: self.stop]
            )
            score = x.reindex(self.data["mask"].index)
            account = simulate(self.data, score, self.start, self.stop, self.context)
            persist(folder, account, score)
            files = {p.name: file_hash(p) for p in folder.iterdir() if p.is_file()}
            write(path, {"plan": plan, "context": self.context, "files": files})
            self.created += 1
            self.seconds += perf_counter() - started
        meta = read(path)
        if meta["context"] != self.context or meta["plan"] != plan:
            raise ValueError("Mismatched replay identity")
        if set(meta["files"]) != {
            "daily.parquet",
            "blocked.parquet",
            "events.json",
            "target.parquet",
            "positions.parquet",
        }:
            raise ValueError("Incomplete account")
        for name, sha in meta["files"].items():
            if file_hash(folder / name) != sha:
                raise ValueError("Account changed: " + name)
        self.files[key] = file_hash(path)
        daily = pd.read_parquet(folder / "daily.parquet")
        if not daily.index.equals(self.mask.index[self.start :]):
            raise ValueError("Wrong replay interval")
        self.cache[key] = daily
        return daily

    def charged(self, meter, request, plan):
        key = self.key(plan)
        identity = {"account": key, "context": self.context}

        def run():
            self.compute(plan)
            return self.files[key]

        stamp = meter.run(request, identity, {"accounts": 1}, run)
        if key not in self.cache and not (self.root / key[:20] / "meta.json").exists():
            raise ValueError("Missing charged replay")
        frame = self.compute(plan)
        if stamp != self.files[key]:
            raise ValueError("Budget result changed")
        return frame
