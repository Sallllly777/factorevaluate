"""Separate replicate performance from the average. Averages are not investable pooled accounts."""

from pathlib import Path

import numpy as np
import pandas as pd
from api_g import D, O
from bank56 import drawdown
from freeze_f import sha
from inputs_e import check, read
from live_f import publish
from policy_g import PREV, Gate, advantages
from report57 import paired
from study_g import SAMPLES, write


def csv(k):
    return pd.read_csv(O / (k + ".csv"))


def desc(d):
    p = d.net_bp
    fees = 5 * d.traded.sum()
    years = p.groupby(p.index.str[:4]).sum()
    return dict(
        net=p.sum(),
        dd=drawdown(p),
        gross=d.gross_bp.sum(),
        fees=fees,
        stress=p.sum() - fees,
        stress15=p.sum() - 2 * fees,
        positive=int((p.groupby(d.period).sum() > 1e-7).sum()),
        y24=years.get("2024"),
        y25=years.get("2025"),
        y26=years.get("2026"),
        active=int((d.gross_position > 1e-7).sum()),
        worst=p.min(),
        stale=d.stale.max() if "stale" in d else 0,
    )


def controls():
    hist = read(O / "history.json")
    decision = csv("decisions")
    opts = csv("proposals_eval")
    details = []
    for (mode, rep), o in opts.groupby(["mode", "rep"]):
        rows = [h for h in hist if h["mode"] == mode and h["rep"] == rep]
        g = Gate()
        rare = 0
        for i, r in enumerate(rows):
            diffs = advantages(rows[:i], PREV[i]["day"])
            rare += int(max(map(len, diffs)) >= 3)
            check(g.step(diffs) == (r["method"], r["event"]))
        dd = decision[(decision["mode"] == mode) & (decision.rep == rep)]
        for policy, d in dd.groupby("policy"):
            details.append(
                dict(
                    mode=mode,
                    rep=rep,
                    policy=policy,
                    periods=len(d),
                    available3=rare,
                    n=len(o),
                    formulas=o.formula.nunique(),
                    shapes=o["shape"].nunique(),
                    repeated=int((o.prior_count > 0).sum()),
                    families=o.family.nunique(),
                    largest_family=o.family.value_counts().max() / len(o),
                    abs_cos=o.cosine.abs().mean(),
                    pair_cos=o.pair_cos.abs().mean(),
                    llm_seats=int(o.source.str.startswith("model").sum()),
                    llm_selected=int(d.source.str.startswith("model").sum()),
                    adopted=int((d.selected != "anchor").sum()),
                    selected_unique=d[d.selected != "anchor"].selected.nunique(),
                    switched=d.switched.sum(),
                    overrides=d.override.sum(),
                    harm=d.harm.sum(),
                    benefit=d.gain.sum(),
                    promoted=int((d.event == "promote").sum()),
                    rollback=int((d.event == "rollback").sum()),
                )
            )
    write("controls", pd.DataFrame(details))


def report():
    controls()
    mapping = csv("mapping")
    detail = []
    summary = []
    diff = []
    attribution = []
    for sample in SAMPLES:
        data = csv(sample + "_daily")
        check(np.allclose(data.net_bp, data.gross_bp - 5 * data.traded, rtol=0, atol=1e-6))
        check((data.signal < data.entry).all() and (data.entry < data.valuation).all())
        by = {k: x.set_index("signal") for k, x in data.groupby("arm")}
        for a in by.values():
            check(
                a.index.is_unique
                and a.index.equals(by["anchor10"].index)
                and len(a) == (696 if sample == "hs300" else 358)
            )
        means = {}
        for (mode, policy, w), e in mapping.groupby(["mode", "policy", "weight"]):
            net = []
            for r in e.itertuples():
                x = by[r.arm]
                detail.append(dict(sample=sample, mode=mode, policy=policy, w=w, rep=r.rep, **desc(x)))
                net.append(x.net_bp.sum())
            avg = by[e.arm.iloc[0]].copy()
            for k in ["net_bp", "gross_bp", "traded", "gross_position"]:
                avg[k] = np.mean([by[t][k].values for t in e.arm], axis=0)
            means[mode, policy, w] = avg
            ref = "memory" if sample == "old400" else "rule"
            bench = by[
                mapping.loc[
                    (mapping["mode"] == ref) & (mapping.policy == "fixed") & (mapping.weight == w),
                    "arm",
                ].iloc[0]
            ].net_bp.sum()
            summary.append(
                dict(
                    sample=sample,
                    mode=mode,
                    policy=policy,
                    w=w,
                    **desc(avg),
                    reference=ref,
                    delta=avg.net_bp.sum() - bench,
                    min_rep=min(net),
                    max_rep=max(net),
                    wins=sum(x > bench + 1e-6 for x in net),
                    draws=len(net),
                )
            )
        for w in (10, 25):
            for m, p, rm, rp in [
                ("joint", "gate", "rule", "fixed"),
                ("joint", "gate", "memory", "fixed"),
                ("joint", "gate", "joint", "fast"),
                ("joint", "gate", "joint", "fixed"),
                ("joint", "gate", "llm", "gate"),
                ("explore", "gate", "joint", "gate"),
                ("memory", "gate", "memory", "fast"),
                ("rule", "gate", "rule", "fast"),
                ("cached", "gate", "memory", "fixed"),
            ]:
                x = means[m, p, w]
                y = means[rm, rp, w]
                meta = dict(sample=sample, w=w, method=m + "_" + p, control=rm + "_" + rp)
                diff.append(dict(**meta, **paired(x, y)))
                for t, v in (x.net_bp - y.net_bp).groupby(x.period).sum().items():
                    if abs(v) > 1e-6:
                        attribution.append(dict(**meta, t=t, delta=v))
    top = pd.DataFrame(summary)
    write("summary", top)
    write("replicates", pd.DataFrame(detail))
    write("paired", pd.DataFrame(diff))
    write("periods", pd.DataFrame(attribution))
    run = read(O / "run.json")
    check(run["inputs"] == sha(D / "picks.json"))
    for k, h in run["hashes"].items():
        check(h == sha(Path(__file__).with_name(k)))
    files = ["design.json", "history.json", "run.json", "proposals.json", "billing.json"] + [
        n + ".csv"
        for n in [
            "decisions",
            "proposals_eval",
            "mapping",
            "summary",
            "replicates",
            "controls",
            "paired",
            "periods",
            *[s + "_daily" for s in SAMPLES],
        ]
    ]
    publish(O / "manifest.json", {k: sha(O / k) for k in files})
    print(top[(top["mode"] == "joint") & (top.policy == "gate")].round(2).to_string(index=False))
