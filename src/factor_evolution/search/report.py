"""Paired deployment results, kept separate from overlapping training opportunities."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.incremental import summary
from ..expression.contracts import digest
from ..expression.research import file_hash
from ..library.hs300 import write
from .accounts import contrast
from .contracts import DAILY, REPORT, STRATEGIES


def metrics(x):
    return {
        **summary(x),
        "fees": {str(f): float((x.gross_bp - f * x.traded).mean()) for f in (0, 5, 10)},
    }


def paired(a, b):
    row = contrast(a, b, "aligned")
    del row["control"], row["treatment"]
    fields = ["gross_bp", "traded", "net_bp"]
    row["identical"] = a.equals(b)
    row["changed_days"] = int((a[fields] != b[fields]).any(axis=1).sum())
    if row["changed_days"] == 0:
        row.update(ci95=None, month_ci95=None, p=None)
    return row


def overview(curves):
    comparisons = {"P2-P1": paired(curves["P1"], curves["P2"])}
    for arm in STRATEGIES:
        for ref in ("base", "self3", "self10", "cord10"):
            comparisons[arm + "-" + ref] = paired(curves[ref], curves[arm])
    return {"metrics": {k: metrics(x) for k, x in curves.items()}, "comparisons": comparisons}


def selection_stats(folds):
    result = {}
    for arm in STRATEGIES:
        x = [row for fold in folds.values() for row in fold["arms"][arm]["trials"]]
        result[arm] = {
            "trials": len(x),
            "positive": sum(r["net"] > 0 for r in x),
            "saving": sum(r["evidence"]["cost"] < 0 for r in x),
            "mean_training_gain": float(np.mean([r["net"] for r in x])) if x else None,
            "fallbacks": sum(r["fallback"] for r in x),
            "logical_accounts": sum(
                f["arms"][arm]["budget"]["charged"]["accounts"] for f in folds.values()
            ),
            "logical_expressions": sum(
                f["arms"][arm]["budget"]["charged"]["expressions"] for f in folds.values()
            ),
        }
    result["overlap"] = sum(
        len(
            {t["key"] for t in f["arms"]["P1"]["trials"]}
            & {t["key"] for t in f["arms"]["P2"]["trials"]}
        )
        for f in folds.values()
    )
    result["different_winners"] = sum(
        f["arms"]["P1"]["winner"] != f["arms"]["P2"]["winner"] for f in folds.values()
    )
    return result


def build(result, curves):
    all_daily = {k: pd.concat([x[k] for x in curves.values()]) for k in next(iter(curves.values()))}
    df = all_daily["base"][["entry", "valuation"]].copy()
    for name, x in all_daily.items():
        for field in (
            "gross_bp",
            "traded",
            "net_bp",
            "blocked_buy",
            "blocked_sell",
            "long",
            "short",
            "industry_l1",
            "size_z",
            "gap_l1",
        ):
            df[name + "_" + field] = x[field]
    df["fold"] = pd.concat([pd.Series(f, index=x["base"].index) for f, x in curves.items()])
    df["P2_minus_P1_bp"] = df["P2_net_bp"] - df["P1_net_bp"]
    for name, fold in result["folds"].items():
        fold["outcome"] = overview(curves[name])
        fold["same_table"] = len({r["allocation"]["table_id"] for r in fold["arms"].values()}) == 1
    total = overview(all_daily)
    annual = {
        str(y): overview({k: x.loc[x.index.year == y] for k, x in all_daily.items()})
        for y in df.index.year.unique()
    }
    result.update(
        totals=total,
        annual=annual,
        opportunities=selection_stats(result["folds"]),
        days=len(df),
        files_verified=sum(len(v) for a in result["accounts"].values() for v in a.values()),
    )
    return df


CANDIDATES = REPORT.with_name("inner_candidates.csv")


def candidate_log(result):
    records = []
    for fold, f in result["folds"].items():
        for arm, fit in f["arms"].items():
            tested = {x["key"]: x for x in fit["trials"]}
            for row in f["table"]["rows"]:
                key = row["key"]
                ranks = fit["allocation"]["candidates"][key]
                trial = tested.get(key, {})
                ev = trial.get("evidence", {})
                log = {
                    "fold": fold,
                    "arm": arm,
                    "key": key,
                    "parent": row["parent"],
                    "window": row["window"],
                    "family": row["family"],
                    "rank_ic": row["rank_ic"],
                    "delta_ic": row["delta_ic"],
                    "common_delta_ic": row["common_delta_ic"],
                    "delta_turn": row["delta_turn"],
                    "coverage": row["coverage"],
                    "ic_rank": ranks["ic_rank"],
                    "reason": ranks["reason"],
                    "selected": ranks["selected"],
                    "submitted": key == fit["winner"],
                    "purpose": trial.get("purpose"),
                    "train_gain_bp": ev.get("net"),
                    "train_gross_gain_bp": ev.get("gross"),
                    "train_fee_delta_bp": ev.get("cost"),
                    "table_id": f["table"]["identity"],
                    "plan_id": row["plan_id"],
                }
                for i, step in enumerate(ranks["steps"], 1):
                    for field in ("rank", "reason", "priority"):
                        log[f"slot{i}_{field}"] = step[field]
                records.append(log)
    return pd.DataFrame(records)


def publish(result, curves):
    daily = build(result, curves)
    daily.to_csv(DAILY)
    candidate_log(result).to_csv(CANDIDATES, index=False, encoding="utf-8-sig")
    result["candidate_hash"] = file_hash(CANDIDATES)
    result["daily_hash"] = file_hash(DAILY)
    result["identity"] = digest({k: v for k, v in result.items() if k != "runtime"})
    write(REPORT, result)
    view(result, daily)
    print("P2-P1", result["totals"]["comparisons"]["P2-P1"]["net"], "bp/day", result["opportunities"])


def view(r, df):
    folds = {}
    for n, f in r["folds"].items():
        rows = {x["key"]: x for x in f["table"]["rows"]}
        arms = {}
        for k in ("P1", "P2"):
            d = f["arms"][k]
            arms[k] = {
                "pick": d["winner"],
                "trials": [
                    [
                        x["key"],
                        x["purpose"],
                        rows[x["key"]]["delta_ic"],
                        x["evidence"]["gross"],
                        x["evidence"]["cost"],
                        x["net"],
                    ]
                    for x in d["trials"]
                ],
            }
        folds[n] = {"members": f["members"], "arms": arms}
    bundle = {
        "folds": folds,
        "dates": df.index.strftime("%Y-%m-%d").tolist(),
        "curves": {
            k: df[[k + "_gross_bp", k + "_traded"]].values.tolist()
            for k in ("base", "P1", "P2", "self3", "cord10")
        },
    }
    template = Path("design/inner_evolution_view.html").read_text(encoding="utf8")
    REPORT.with_suffix(".html").write_text(
        template.replace("__DATA__", json.dumps(bundle, allow_nan=False)), encoding="utf8"
    )
