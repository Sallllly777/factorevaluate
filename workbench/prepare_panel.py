"""Research-machine-only build. Never distribute the individual security file."""

import hashlib
import json
import sys
from pathlib import Path

sys.path[:0] = ["tools", "src", "modules/memory_v1/src", "modules/llm_v1"]
from offline_guard import install

guard = install()
import numpy as np
from evolve53 import Prefix
from fe_memory.base import inputs

from factor_evolution.search.generations.engine import STYLES


def save(obj, dest):
    blob = json.dumps(obj, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_bytes(blob)
    print(dest, len(blob), hashlib.sha256(blob).hexdigest(), flush=True)


def run():
    data, _, cal = inputs()
    m = data["market"]
    start, end = cal["25"][1:]
    offset = start - 48
    mask = data["mask"].to_numpy(bool)
    fields = {k: s.where(data["mask"]).to_numpy() for k, s in data["scores"].items()}
    fields["rev"] = (
        (-Prefix(data, end).fields["returns"].rolling(5).sum())
        .where(data["mask"])
        .rank(axis=1, pct=True)
        .to_numpy()
    )
    for k in STYLES:
        fields[k] = data["risk"][k].where(data["mask"]).rank(axis=1, pct=True).to_numpy()
    config = {
        "schema": "6D.1",
        "warm": 48,
        "dates": [str(x.date()) for x in m.days[offset : end + 2]],
        "factors": sorted(data["scores"]),
        "styles": list(STYLES),
    }

    def init(width, unit):
        return dict(
            **config,
            width=width,
            unit=unit,
            scores={k: [] for k in fields},
            bp=[],
            permits=[],
            convert=[],
        )

    whole = init(len(m.names), "stock")
    public = init(20, "basket")
    bucket = {}
    smallest = 100
    rng = np.random.default_rng(621)
    for t in range(offset, end):
        active = np.flatnonzero(mask[t])
        groups = [[] for _ in range(public["width"])]
        for j in active:
            if j in bucket:
                groups[bucket[j]].append(j)
        for j in rng.permutation([j for j in active if j not in bucket]):
            n = min(range(len(groups)), key=lambda k: len(groups[k]))
            groups[n].append(j)
            bucket[j] = n
        smallest = min(smallest, min(map(len, groups)))
        if smallest < 6:
            raise ValueError("Insufficient aggregation")
        for key, matrix in fields.items():
            x = matrix[t]
            if np.nanmax(x) > 1.0001 or np.nanmin(x) < -0.0001:
                raise ValueError(("rank input", key))
            whole["scores"][key].append(
                np.where(np.isfinite(x), np.rint(x * 10000), -1).astype(int).tolist()
            )
            public["scores"][key].append(
                [
                    round(np.nanmean(x[g]) * 10000) if np.isfinite(x[g]).sum() >= 6 else -1
                    for g in groups
                ]
            )
        buy, sell = data["permits"]
        whole["permits"].append((buy[t + 1].astype(int) + 2 * sell[t + 1] + 4 * m.st[t + 1]).tolist())
        growth = m.growth[t + 2].copy()
        exchange = []
        for i, j, factor in m.exchanges.get(t + 2, []):
            growth[i] = factor
            exchange.append([int(i), int(j)])
        whole["convert"].append(exchange)
        whole["bp"].append(np.round((growth - 1) * 1e4, 6).tolist())
        public["bp"].append([round(float((growth[g].mean() - 1) * 1e4), 4) for g in groups])
    if guard:
        raise RuntimeError(guard)
    print(start, end, smallest, config["dates"][48], config["dates"][-1], len(fields))
    public["minimum"] = smallest
    save(whole, Path(".local/workbench6/private-stock.json"))
    save(public, Path("workbench/baskets.json"))


if __name__ == "__main__":
    run()
