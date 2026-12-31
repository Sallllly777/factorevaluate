"""Train-only portfolio defect diagnostics and parent selection."""

from pathlib import Path

import numpy as np
from fe_memory.base import check, digest, inputs, read, seal
from fourth.evolve import seed_node
from grammar53 import ELIGIBLE
from selection53 import ROOT as OLD
from selection53 import Panel, simulate, source

from factor_evolution.library.registry import Library
from factor_evolution.search.contracts import START

ROOT = Path(".local/llm_v1/study53b")
OUT = Path("reports/llm_v1/study53b")


def diagnose(b, x):
    check(len(b) >= 120 and b.index.equals(x.index))
    d = x.net_bp - b.net_bp
    tail = b.net_bp <= b.net_bp.quantile(0.2)
    recent = d.iloc[-120:]
    se = recent.to_numpy().reshape(24, 5).mean(1).std(ddof=1) / np.sqrt(24)
    cost = (x.traded - b.traded).mean() * 5
    rescue = d[tail].mean()
    risk = {k: float(x[k].mean() - b[k].mean()) for k in ("industry_l1", "vol20_abs", "beta60_abs")}
    margin = d.mean() - 0.5 * d.std(ddof=1) / np.sqrt(len(d))
    score = 0.55 * margin + 0.25 * (recent.mean() - 0.5 * se) + 0.20 * rescue - max(0.0, cost)
    strong = x.net_bp.mean() > 0 and d.mean() > 0 and score > 0
    return dict(
        strong=bool(strong),
        score=float(score),
        stats=[round(float(v), 5) for v in (x.net_bp.mean(), d.mean(), recent.mean(), x.traded.mean())],
        defect=[
            round(float(v), 5)
            for v in (
                b.net_bp.mean(),
                b.net_bp[tail].mean(),
                rescue,
                5 * b.traded.mean(),
                cost,
                *risk.values(),
            )
        ],
    )


def run():
    folds, _ = source()
    old = read(OLD / "experiment.json")
    data, src, cal = inputs()
    n = max(f["search"] for f in folds.values())
    p = Panel(data, n)
    families = {k: family for family, keys in src["lanes"].items() for k in keys}
    with Library(":memory:", data["task"]) as lib:
        seeds = {
            k: seed_node(lib, dict(src["meta"][k], alias=k, family=families[k]), p)
            for k in sorted(ELIGIBLE)
        }
    base = simulate(data, p, p.target(None), START, n)
    bank = {k: simulate(data, p, p.target(s), START, n) for k, s in seeds.items()}
    ranks = {}
    for t, f in folds.items():
        m = f["search"] - START
        b = base.iloc[:m]
        check(b.valuation.iloc[-1] < data["mask"].index[f["review"][0][0]])
        table = {k: diagnose(b, x.iloc[:m]) for k, x in bank.items()}
        best = min(table, key=lambda k: (not table[k]["strong"], -table[k]["score"], k))
        prev = old["parents"][t]["seed"]
        check(seeds[prev["alias"]] == prev)
        ranks[t] = dict(old=prev["alias"], new=best, stats=table, stop=f["search"])
        print(t, prev["alias"], best, table[best]["strong"], flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(ROOT / "parents.json", dict(seeds=seeds, ranks=ranks, folds=digest(folds)))
