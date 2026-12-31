"""Score only on trailing data. The third seat diversifies incremental P&L, not raw signal labels."""

from pathlib import Path

import numpy as np
import pandas as pd
from expand52 import ROOT as OLD
from expand52 import periods, simulate
from fe_memory.base import FOUR, check, digest, inputs, read, seal
from fourth.portfolio import Panel

from factor_evolution.search.generations.engine import gates
from factor_evolution.search.report import metrics

ROOT = Path(".local/llm_v1/study53")
OUT = Path("reports/llm_v1/study53")


def source():
    locked = read(OLD / "locked.json")
    check(digest(locked) == "e5ad58903c6bd750b6cdba2d048d8bd8cc97d7d44d84071ac6fa5f181b7f1069")
    pool = read(OLD / "qualified.json")
    check(digest(pool) == locked["qualified"])
    return locked["record"], pool


def review(data, p, node, f, ref):
    def get(a, b, child):
        return simulate(data, p, p.target(child).iloc[a:b], a, b)

    old = []
    new = []
    last = f["search"] + 1
    for a, b in f["review"]:
        check(last < a and b + 1 < f["first"] and b - a == 40)
        last = b + 1
        if (a, b) not in ref:
            ref[a, b] = get(a, b, None)
        old.append(ref[a, b])
        new.append(get(a, b, node))
    x, y = pd.concat(old), pd.concat(new)
    check(
        x.index.equals(y.index)
        and len(x) == 120
        and y.valuation.iloc[-1] < data["mask"].index[f["first"]]
    )
    diff = (y.net_bp - x.net_bp).to_numpy()
    risk = gates({"net": 1.0}, dict(net=0.0, control=metrics(x), treatment=metrics(y)), FOUR["gate"])
    risk = [k for k in risk if k not in ("negative_net", "below_anchor", "no_parent_gain")]
    blocks = diff.reshape(3, 40).mean(axis=1)
    se = diff.reshape(24, 5).mean(axis=1).std(ddof=1) / np.sqrt(24)
    trade = float((y.traded - x.traded).mean())
    # One half standard error margin and a stress charge on extra turnover only.
    edge = float(diff.mean() - 0.5 * se - 5 * max(0.0, trade))
    reasons = list(risk)
    if edge <= 0:
        reasons.append("margin")
    if (blocks > 0).sum() < 2:
        reasons.append("minority")
    return dict(
        blocks=blocks.tolist(),
        series=diff.tolist(),
        edge=edge,
        median=float(np.median(blocks)),
        se=float(se),
        turn_delta=trade,
        veto=reasons,
    )


def similar(x, y):
    a = np.array(x["audit"]["series"], dtype=float)
    b = np.array(y["audit"]["series"], dtype=float)
    a -= a.mean()
    b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(abs(a @ b) / denom) if denom > 1e-12 else 1.0


def slate(rows):
    chosen = []
    for i in range(3):
        pool = [r for r in rows if all(r["seat"] != a["seat"] for a in chosen)]
        if not pool:
            break
        diverse = [r for r in pool if all(r["node"]["family"] != a["node"]["family"] for a in chosen)]

        def key(r, i=i):
            m = r["audit"]
            if i == 0:
                return -r["anchor_gain"], r["id"]
            if i == 1:
                return -m["median"], -r["anchor_gain"], r["id"]
            return max(similar(r, a) for a in chosen), -m["edge"], r["id"]

        chosen.append(min(diverse or pool, key=key))
    return chosen


def pick(rows, keep=True):
    if keep:
        ok = [r for r in rows if not r["audit"]["veto"]]
        return (
            min(ok, key=lambda r: (-r["audit"]["edge"], -r["anchor_gain"], r["id"]))["id"]
            if ok
            else None
        )
    return min(rows, key=lambda r: (-r["anchor_gain"], r["id"]))["id"] if rows else None


def policies(f, rows):
    old = [next(r for r in rows if r["id"] == x["id"]) for x in f["rows"]]
    new = slate(rows)
    check(len(new) == 3 and pick(old, False) == f["rules"]["R1"])
    return {
        key: dict(slate=[x["id"] for x in s], choice=choice)
        for key, s, choice in (
            ("B0", old, None),
            ("R1", old, pick(old, False)),
            ("R2a", old, f["rules"]["R2a"]),
            ("R2b", old, f["rules"]["R2b"]),
            ("NewPool", new, pick(new, False)),
            ("KeepOnly", old, pick(old)),
            ("PoolKeep", new, pick(new)),
        )
    }


def prepare():
    folds, pool = source()
    data, src, cal = inputs()
    check(digest(periods(cal)) == digest(read(OLD / "design.json")["periods"]))
    p = Panel(data, max(x["cut"] for x in folds.values()))
    root = ROOT / "audit"
    root.mkdir(parents=True, exist_ok=True)
    ref = {}
    plans = {}
    for t, f in folds.items():
        path = root / (t + ".json")
        if path.exists():
            rows = read(path)
        else:
            rows = [dict(r, audit=review(data, p, r["node"], f, ref)) for r in pool[t]]
            seal(path, rows)
        check(digest([{k: v for k, v in r.items() if k != "audit"} for r in rows]) == digest(pool[t]))
        for x in f["rows"]:
            y = next(r for r in rows if r["id"] == x["id"])
            check(np.allclose(y["audit"]["blocks"], [b["net"] for b in x["blocks"]], rtol=0, atol=1e-9))
        plans[t] = policies(f, rows)
        print(t, len(rows), bool(plans[t]["PoolKeep"]["choice"]), flush=True)
    seal(ROOT / "base.json", plans)
    print("base", digest(plans))
