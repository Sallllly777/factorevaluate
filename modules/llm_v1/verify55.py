"""Offline reconciliation of 5C.3c results and routing of the previous study's edits."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from collections import Counter

import numpy as np
import pandas as pd
from control55 import OUT, ROOT, Router, diversify
from fe_memory.base import check, digest, read, seal
from grammar53 import compact
from lineage55 import vol_tree
from study55 import source55


def route_prior(exp, prior):
    def vol(k):
        return compact(vol_tree(exp["seeds"][k]))

    def smooth(k):
        return ["ts_decay_linear", compact(exp["seeds"][k]["tree"]), 5]

    def replace(k):
        return ["ts_decay_linear", compact(exp["seeds"][k]["tree"])[1], 10]

    catalog = Router({"vol_scale": vol, "decay": smooth, "inner": replace})
    known = {
        digest(value): key
        for key, value in [
            ("vol_scale", ["safe_div", "X", ["ts_std", "returns", 20]]),
            ("decay", ["ts_decay_linear", "X", 5]),
            ("inner", ["ts_decay_linear", "A", 10]),
        ]
    }
    out = []
    for t, byarm in prior.items():
        for arm in ("Old", "New", "Fix"):
            row = byarm[arm]
            act = row["edit"]
            key = known.get(digest(act["expr"]), "pending") if act["node"] == "N0" else "pending"
            tree = catalog.resolve(row["seat"], key)
            state = catalog.events[-1]["state"]
            if tree is not None:
                check(tree == compact(row["node"]["tree"]))
            out.append(
                dict(
                    period=t,
                    arm=arm,
                    parent=row["seat"],
                    state=state,
                    operation=key,
                    exact=tree is not None,
                )
            )
    check(len(out) == 72 and all(x["exact"] for x in out))
    pd.DataFrame(out).to_csv(OUT / "rules.csv", index=False)
    return dict(Counter(x["state"] for x in out))


def verify():
    folds, exp, prior = source55()
    log = read(ROOT / "selection.json")
    design = read(ROOT / "design.json")
    branches = read(ROOT / "lineage.json")
    check(design["allocation"] == diversify(exp))
    check(len(log) == 24 and sum(x["case"] for x in log.values()) == 11)
    check(read(OUT / "report.json")["selection"] == digest(log))
    for t, rec in log.items():
        f = folds[t]
        check(rec["search"] + 1 < f["review"][0][0] and f["cut"] + 1 < f["first"])
        for k, r in rec["records"].items():
            check(r["accepted"] == (not r["reasons"]))
            if k != "G0":
                check(branches["nodes"][k]["origin"] == branches["nodes"][r["parent"]]["plan_id"])
        if rec["deployed"]:
            x = rec["records"][rec["deployed"]]
            check(
                x["accepted"]
                and not x["audit"]["veto"]
                and design["allocation"][t]["selected"] == "CN02"
            )
    z = pd.read_csv(OUT / "risk.csv")
    check(len(z) == 479 and z.Risk.between(0.25, 1).all())
    check((pd.to_datetime(z.last_valuation) <= pd.to_datetime(z.signal)).all())
    check(read(OUT / "confirmation.json")["digest"] == digest(read(ROOT / "confirmation.json")))
    results = {}
    counts = {}
    for key, file in [
        ("report", "daily"),
        ("supplement", "supplement_daily"),
        ("confirmation", "confirmation_daily"),
    ]:
        stats = read(OUT / (key + ".json"))["metrics"]
        table = pd.read_csv(OUT / (file + ".csv"))
        check(set(table.arm) == set(stats))
        for arm, frame in table.groupby("arm"):
            x = frame.set_index("signal")
            check(len(x) == 479 and x.index.is_unique and x.index.is_monotonic_increasing)
            for field, fee in [("net_bp", 5), ("stress_net_bp", 10)]:
                check(np.allclose(x[field], x.gross_bp - fee * (x.buy + x.sell), atol=1e-8, rtol=0))
            check(abs(x.net_bp.sum() - stats[arm]["cumulative_bp"]) < 1e-7)
            if arm in results:
                check(x.equals(results[arm]))
            results[arm] = x
        counts[key] = len(stats)
    base = results["B0"]
    attrib = {}
    for k in (
        "Risk",
        "DD",
        "Vol",
        "Static75",
        "StaticTrain",
        "Buffer",
        "BufferTrend",
        "Trend",
        "BufferRisk",
        "G2_four",
        "G3_four",
    ):
        x = results[k]
        delta = x.net_bp - base.net_bp
        check(
            abs(delta.sum() - ((x.gross_bp - base.gross_bp).sum() + (base.traded - x.traded).sum() * 5))
            < 1e-7
        )
        attrib[k] = dict(
            net=float(delta.sum()),
            gross=float((x.gross_bp - base.gross_bp).sum()),
            saved=float((base.traded - x.traded).sum() * 5),
            up=float(delta[base.net_bp > 0].sum()),
            down=float(delta[base.net_bp <= 0].sum()),
            without_best=float(delta.sum() - delta.max()),
            best=delta.idxmax(),
            without_best5=float(delta.sum() - delta.nlargest(5).sum()),
            worst=delta.idxmin(),
            worst_bp=float(delta.min()),
            breakeven_bp=float(x.gross_bp.sum() / x.traded.sum()),
        )
    margin = results["Static75"].net_bp - 0.75 * base.net_bp
    extra = dict(
        counts=counts,
        routing=route_prior(exp, prior),
        reused=dict(Counter(x["state"] for x in branches["events"])),
        total_days=sum(counts.values()) * 479,
        attribution=attrib,
        static75_nonproportional=dict(
            days=int((margin.abs() > 1e-7).sum()),
            largest=margin.idxmax(),
            difference=float(margin.max()),
        ),
    )
    seal(OUT / "verification.json", extra)
    print(counts, extra["routing"], extra["reused"], extra["total_days"])
    for k in ("Risk", "Buffer", "BufferTrend", "StaticTrain"):
        print(k, attrib[k])


if __name__ == "__main__":
    verify()
    check(not guard)
