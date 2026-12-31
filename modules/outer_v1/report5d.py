"""Report only. No policy selection or modification during analysis."""

import json

import pandas as pd
from bank56 import drawdown
from fe_memory.base import file_hash, read
from panel5d import OUT
from report57 import paired
from wire5d import ROOT


def report(raw, bill):
    OUT.mkdir(exist_ok=True, parents=True)

    def dump(file, obj):
        (OUT / file).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
        )

    def export(name, df):
        df.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")

    dump("usage.json", bill)
    dump("design.json", read(ROOT / "design.json"))
    dump("events.json", raw["events"])
    frames = {k: pd.DataFrame(v) for k, v in raw.items()}
    for k, v in frames.items():
        export(k, v)
    daily = frames["daily"]
    decisions = frames["decisions"]
    stats = []
    pairs = []
    diagnostics = []
    for sample, low, high in [("all", 0, 36), ("dev", 0, 24), ("late", 24, 36)]:
        choices = decisions[decisions.i.between(low, high - 1)]
        periods = choices.period.unique()
        paths = {
            k: x.set_index("signal").sort_index()
            for k, x in daily[daily.period.isin(periods)].groupby("arm")
        }
        for k, x in paths.items():
            d = choices[choices.arm == k]
            cost = 5 * x.traded.sum()
            stats.append(
                dict(
                    sample=sample,
                    arm=k,
                    days=len(x),
                    net=x.net_bp.sum(),
                    gross=x.gross_bp.sum(),
                    fees=cost,
                    stress=x.net_bp.sum() - cost,
                    dd=drawdown(x.net_bp),
                    active=(d["count"] > 0).sum(),
                    errors=d.error.sum(),
                    loss=d.loss.sum(),
                    reuse_periods=(d.old > 0).sum(),
                    reuse_errors=d.reuse_error.sum(),
                    reuse_loss=d.reuse_loss.sum(),
                    missed=d.missed.sum(),
                    vs_trend=x.net_bp.sum() - paths["BufferTrend"].net_bp.sum(),
                )
            )
        tests = (
            [("D", k) for k in paths if k != "D"]
            + [("Age", "Raw"), ("Fixed", "Age"), ("Fixed", "Raw"), ("E", "Fixed")]
            + [("Guard_" + k, "Mix_" + k + "_Trend") for k in ("R", "RM", "LM")]
        )
        for a, b in tests:
            result = paired(paths[a], paths[b])
            pairs.append(
                dict(sample=sample, arm=a, ref=b, stress=result["delta"] - result["cost"], **result)
            )
        for k, group in frames["budget"].groupby("arm"):
            g = group[group.period.isin(periods)]
            diagnostics.append(
                dict(
                    sample=sample,
                    arm=k,
                    slots=g.slots.sum(),
                    within_period_distinct=g.distinct.sum(),
                    distinct_all=len({s for items in g.lineage for s in items}),
                    api=g.api.sum(),
                )
            )
    export("summary", pd.DataFrame(stats))
    export("pairs", pd.DataFrame(pairs))
    export("capacity", pd.DataFrame(diagnostics))
    files = [k + ".csv" for k in [*frames, "summary", "pairs", "capacity"]] + [
        "events.json",
        "usage.json",
        "design.json",
    ]
    dump("manifest.json", {f: file_hash(OUT / f) for f in files})
    print(pd.DataFrame(stats).query("sample=='all'").round(2).to_string(index=False))
