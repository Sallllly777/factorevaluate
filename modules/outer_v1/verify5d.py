"""Audit receipts and decision clocks, re-judge every promotion and reconcile portfolio PnL."""

from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from fe_memory.base import check, digest, file_hash, read
from live5d import bill, job, receive
from panel5d import OUT, PREV
from policy5d import Policy, options, packet, statistical
from run5d import ROOT, design, finish


def near(a, b):
    check(np.allclose(a, b, rtol=0, atol=1e-7))


def judge(src, name, wide=False):
    hist = [x for x in src["decisions"] if x["arm"] == name]
    trials = [x for x in src["probes"] if wide or x["arm"] == name + "_probe"]
    events = [x for x in src["events"] if wide or x["arm"] == name]
    stack = [Policy()]
    prev = [0] * 4
    check(len(hist) == len(trials) == 36 and len(events) == 8)
    for j, e in enumerate(events, 1):
        i = 4 * j
        first = hist[i]["first"]
        cutoff = hist[i + 4]["first"] if i + 4 < len(hist) else hist[-1]["stop"] + 1
        before = stack[-1]
        p, refs = packet(before, hist[:i], first, prev)
        check(j == e["epoch"] and e["digest"] == digest(p) and refs == e["evidence"])
        if name == "D":
            check(p == read(job(j)))
            receipt = receive(j, p)
            usage = receipt["usage"]
            check(usage["hit"] + usage["miss"] <= 2000 and usage["output"] <= 256)
            idx = receipt["decision"]["id"] if receipt["state"] == "valid" else None
        else:
            idx = statistical(p)
        menu = options(before)
        action = list(menu)[idx - 1] if idx else "invalid"
        challenger = menu.get(action, before)
        check(
            e["before"] == before.vector()
            and e["action"] == action
            and e["proposed"] == challenger.vector()
        )
        check(e["compared"] == [x["period"] for x in hist[i : i + 3]])
        for a, b in zip(hist[i : i + 4], trials[i : i + 4], strict=True):
            check(a["policy"] == before.uid() and b["policy"] == challenger.uid())
            check(a["generation"].split("|")[0] == b["generation"].split("|")[0])
            if wide:
                check(a["generation"] == b["generation"])
        outcome = {}
        prev = finish(name, j, stack, challenger, outcome, hist[i : i + 4], trials[i : i + 4], cutoff)
        check(all(e[k] == v for k, v in outcome.items()) and e["last"] < e["cut"])


def reconcile(src, n):
    d = pd.DataFrame(src["decisions"])
    y = pd.DataFrame(src["daily"])
    check(len(y) == 696 * n and len(d) == 36 * n and not y.duplicated(["arm", "signal"]).any())
    check((y.signal < y.entry).all() and (y.entry < y.valuation).all() and (y.traded >= 0).all())
    near(y.net_bp, y.gross_bp - 5 * y.traded)
    ix = ["arm", "period"]
    agg = y.groupby(ix).agg(net=("net_bp", "sum"), days=("signal", "size"), traded=("traded", "sum"))
    x = d.set_index(ix).sort_index()
    check(agg.index.equals(x.index))
    near(agg.net, x.net)
    near(agg.days, x.stop - x["first"])
    near(x.net - 5 * agg.traded, x.stress)
    for r in src["decisions"] + src["probes"]:
        check(r["maturity"] == r["stop"] + 1 and r.get("last_evidence", -1) < r["first"])
        near(r["net"] - r["keep"], r["lift"])
        for key, err, loss in [("lift", "error", "loss"), ("reuse", "reuse_error", "reuse_loss")]:
            check(r[err] == int(r[key] < -1e-7))
            near(r[loss], max(0, -r[key]))
        if not r["old"]:
            near(r["reuse"], 0)
    return d, y


def verify():
    for f, h in read(OUT / "manifest.json").items():
        check(file_hash(OUT / f) == h)
    check(design() == read(ROOT / "design.json") == read(OUT / "design.json"))
    a, b = [read(ROOT / f) for f in ["controls.json", "model.json"]]
    src = {k: a[k] + b[k] for k in a}
    d, y = reconcile(src, 16)
    for k in ["D", "E"]:
        judge(src, k)
    clock = {(r["arm"], r["period"]): r["first"] for r in src["decisions"]}
    for s in src["scores"]:
        check(s["last_read"] < clock[s["arm"], s["period"]])
        if s["chosen"]:
            check(not s["veto"] and s["value"] > 0)
    budget = src["budget"]
    check(
        len({(r["arm"], r["period"]) for r in budget}) == 36 * 8 and sum(r["api"] for r in budget) == 8
    )
    for r in budget:
        check(r["slots"] == len(r["lineage"]) == 3 and r["distinct"] == len(set(r["lineage"])))
    for sample in ("dev", "test"):
        prev = pd.read_csv(PREV / sample / "daily.csv")
        for name in [
            "Buffer",
            "BufferTrend",
            *[f"{m}_{k}_Trend" for m in ("Mix", "Terminal") for k in ("R", "RM", "LM")],
        ]:
            old = prev[prev.arm == name].set_index("signal")
            near(y[y.arm == name].set_index("signal").loc[old.index].net_bp, old.net_bp)
    fees = bill()
    check(fees == read(OUT / "usage.json") and Decimal(fees["tariff_cny"]) <= Decimal("0.05"))
    summary = pd.read_csv(OUT / "summary.csv")
    for sample, m in [("all", d), ("dev", d[d.i < 24]), ("late", d[d.i >= 24])]:
        table = summary[summary["sample"] == sample].set_index("arm").sort_index()
        for k, j in [
            ("net", "net"),
            ("stress", "stress"),
            ("loss", "loss"),
            ("errors", "error"),
            ("reuse_errors", "reuse_error"),
            ("reuse_loss", "reuse_loss"),
        ]:
            near(table[k], m.groupby("arm")[j].sum())
    if (ROOT / "width_checked.json").exists():
        wide = read(ROOT / "width_checked.json")
        check(file_hash(Path(__file__).with_name("width5d.py")) == wide["code"])
        if (ROOT / "width.json").exists():
            original = read(ROOT / "width.json")
            check(all(wide[k] == original[k] for k in ["decisions", "probes", "events", "daily"]))
        reconcile(wide, 2)
        judge(wide, "WideE", True)
        check(all(len(set(x["generation"].split("|"))) == 3 for x in wide["decisions"]))
        for k in ["decisions", "daily", "probes", "events"]:
            check(
                (OUT / "diagnostic" / (k + ".csv")).read_text(encoding="utf8")
                == pd.DataFrame(wide[k]).to_csv(index=False, lineterminator="\n")
            )
        print("Diagnostic verified: 2 x 36 x 3 unique within period.")
    print("Verified 16 paths, 11136 days, 576 decisions, 16 policy verdicts and 8 local receipts.")
