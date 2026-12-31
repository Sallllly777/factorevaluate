"""Aggregate once per signal, never as overlapping research trial PnL."""

from decimal import Decimal
from pathlib import Path

import live_compact as two
import live_d2 as one
import numpy as np
import pandas as pd
from bank56 import drawdown
from compact_d2 import ROOT as SECOND
from compact_d2 import decode
from report57 import paired
from second_d2 import design as second_design
from study_d2 import BASE, DEST, OUT, check, design, digest, file_hash, read, seal
from study_d2 import GROUPS as MAIN

GROUPS = MAIN + ("Example",)


def collect():
    check(design() == read(DEST / "design.json") and second_design() == read(SECOND / "design.json"))
    data = [read(DEST / f) for f in ["ref.json", "rule.json"]] + [read(SECOND / "model.json")]
    bad = read(DEST / "model.json")
    anchor = read(DEST / "anchor.json")
    check(anchor["code"] == file_hash(Path(__file__).with_name("anchor_d2.py")))
    data.append(anchor)
    check(not any(r["model_valid"] for r in bad["routes"]))
    check(
        [r["net_bp"] for r in bad["daily"]]
        == [r["net_bp"] for r in data[1]["daily"] if r["arm"] in ("Value", "Value_X")]
    )
    first, second = one.bill(), two.bill()
    total = sum(Decimal(v["tariff_cny"]) for v in (first, second))
    check(total <= Decimal(".33"))
    fees = dict(first=first, second=second, total_cny=str(total), settled=False)
    return {k: sum([d[k] for d in data], []) for k in data[0]}, fees


def reconcile(raw):
    d = pd.DataFrame(raw["decisions"])
    y = pd.DataFrame(raw["daily"])
    check(
        y.signal.nunique() == 696 and len(y) == 696 * 32 and not y.duplicated(["signal", "arm"]).any()
    )
    check(len(d) == 36 * 32 and not d.duplicated(["period", "arm"]).any())
    check((y.signal < y.entry).all() and (y.entry < y.valuation).all())

    def near(a, b):
        check(np.allclose(a, b, rtol=0, atol=1e-7))

    near(y.net_bp, y.gross_bp - 5 * y.traded)
    ix = ["arm", "period"]
    agg = y.groupby(ix).agg(net=("net_bp", "sum"), days=("net_bp", "size"), traded=("traded", "sum"))
    table = d.set_index(ix).sort_index()
    check(table.index.equals(agg.index))
    near(table.net, agg.net)
    near(table.stress, agg.net - 5 * agg.traded)
    near(table.stop - table["first"], agg.days)
    near(d.net - d.keep, d.lift)
    near(d.loss, np.maximum(0, -d.lift))
    near(d.reuse_loss, np.maximum(0, -d.reuse))
    near(d.error, (d.lift < -1e-7).astype(int))
    near(d.reuse_error, (d.reuse < -1e-7).astype(int))
    ref = {(r["arm"], r["period"]): r for r in raw["decisions"]}
    for name in BASE + GROUPS:
        for t in d.period.unique():
            a, b = ref[name, t], ref[name + "_X", t]
            check(
                all(
                    a[k] == b[k] for k in ["generation", "weights", "keys", "maturity", "first", "stop"]
                )
            )
    events = raw["routes"]
    check(len(events) == 180)
    for name in GROUPS:
        seen = []
        routes = [x for x in events if x["mode"] == name]
        check(len(routes) == 36)
        for i, r in enumerate(routes):
            dt = ref[name, r["period"]]
            g = [r["anchor"], r["slot2"], r["slot3"]]
            check(r["i"] == dt["i"] == i and dt["generation"].split("|") == g and len(set(g)) == 3)
            check(dt["last_evidence"] == r["latest"] < dt["first"])
            if name != "Plain":
                check(len({x.split("/")[0] for x in g}) >= 2)
                check(not set(g[1:]).intersection(z for row in seen[-3:] for z in row))
            seen.append(g)
            if name == "LLM":
                packet = read(two.job(i + 1))
                check(digest(dict(packet, role="replace")) == r["packet"])
                receipt = two.receive(i + 1, packet)
                check((receipt["state"] == "valid") == r["model_valid"])
                if r["model_valid"]:
                    check(r["route_id"] == receipt["decision"]["id"])
                    decode(packet, receipt["decision"])
    for s in raw["scores"]:
        check(s["last_read"] < ref[s["arm"], s["period"]]["first"])
    print("32 paths, 22272 daily rows, 180 routes verified")


def tables(raw):
    summary = []
    results = []
    eff = []
    daily = pd.DataFrame(raw["daily"])
    d = pd.DataFrame(raw["decisions"])
    routes = pd.DataFrame(raw["routes"])
    edits = pd.DataFrame(raw["edits"])
    for sample, a, b in [("all", 0, 36), ("dev", 0, 24), ("late", 24, 36)]:
        sub = d[d.i.between(a, b - 1)]
        paths = {
            k: g.set_index("signal").sort_index()
            for k, g in daily[daily.period.isin(sub.period)].groupby("arm")
        }
        for name, x in paths.items():
            z = sub[sub.arm == name]
            fee = 5 * x.traded.sum()
            summary.append(
                dict(
                    sample=sample,
                    arm=name,
                    days=len(x),
                    gross=x.gross_bp.sum(),
                    fees=fee,
                    net=x.net_bp.sum(),
                    stress=x.net_bp.sum() - fee,
                    turn=x.traded.sum(),
                    mean_position=x.gross_position.mean(),
                    dd=drawdown(x.net_bp),
                    active=(z["count"] > 0).sum(),
                    error=z.error.sum(),
                    loss=z.loss.sum(),
                    old=(z.old > 0).sum(),
                    reuse_error=z.reuse_error.sum(),
                    reuse_loss=z.reuse_loss.sum(),
                )
            )
            if name in GROUPS + ("WideFixed", "WideE", "Fixed"):
                items = [r.split("|") for r in z.generation]
                selected = [k.split("|") for k in z["keys"]]
                info = dict(
                    sample=sample,
                    arm=name,
                    slots=3 * len(z),
                    presented=sum(map(len, items)),
                    unique=len({k for r in items for k in r}),
                    mean_roots=np.mean([len({k.split("/")[0] for k in r}) for r in items]),
                    new_admitted=sum(
                        len(set(k[1:]) & set(s)) for k, s in zip(items, selected, strict=True)
                    ),
                )
                if name in GROUPS:
                    r = routes[(routes["mode"] == name) & routes.i.between(a, b - 1)]
                    new = set((u.period, k) for u in r.itertuples() for k in [u.slot2, u.slot3])
                    h = edits[(edits.arm == name) & edits.i.between(a, b - 1)]
                    h = h[[(v.period, v.child) in new for v in h.itertuples()]]
                    check(len(h) == 2 * len(z) and h.proposed.all())
                    pos = h.marginal > 1e-7
                    admitted = h.weight > 0
                    info.update(
                        repeat=r.repeat.sum(),
                        continued=(r.action == "continue").sum(),
                        parent_wins=(h.parent_bp > 1e-7).sum(),
                        anchor_wins=(h.buffer_bp > 1e-7).sum(),
                        dual=((h.parent_bp > 1e-7) & (h.buffer_bp > 1e-7)).sum(),
                        positive=pos.sum(),
                        positive_admitted=(pos & admitted).sum(),
                        losing_admitted=(~pos & admitted).sum(),
                        direct_model=2 * r.model_valid.sum()
                        - (r.model_valid & (r.reason2 != "")).sum()
                        - (r.model_valid & (r.reason3 != "")).sum(),
                    )
                eff.append(info)
        tests = (
            [("LLM_X", k) for k in paths if k != "LLM_X"]
            + [(k + "_X", k) for k in BASE + GROUPS]
            + [
                (i + s, j + s)
                for i, j in [
                    ("Diverse", "Plain"),
                    ("Value", "Diverse"),
                    ("LLM", "Value"),
                    ("Diverse", "WideFixed"),
                    ("Value", "WideFixed"),
                    ("LLM", "WideFixed"),
                    ("LLM", "Diverse"),
                ]
                for s in ("", "_X")
            ]
        )
        for left, right in dict.fromkeys(tests):
            p = paired(paths[left], paths[right])
            results.append(dict(sample=sample, arm=left, ref=right, stress=p["delta"] - p["cost"], **p))
    return dict(summary=summary, pairs=results, efficiency=eff)


def compile_report(action):
    raw, bill = collect()
    reconcile(raw)
    OUT.mkdir(exist_ok=True, parents=True)
    for f, obj in [("usage", bill), ("design", second_design())]:
        seal(OUT / (f + ".json"), obj)
    exports = {**raw, **tables(raw)}
    files = ["design.json", "usage.json"]
    for name, items in exports.items():
        f = OUT / (name + ".csv")
        text = pd.DataFrame(items).to_csv(index=False, lineterminator="\n")
        if action == "verify":
            check(f.read_text(encoding="utf-8-sig") == text)
        else:
            f.write_text(text, encoding="utf-8-sig")
        files.append(f.name)
    seal(OUT / "manifest.json", {f: file_hash(OUT / f) for f in files})
    print("Verified", len(files), "exports")
