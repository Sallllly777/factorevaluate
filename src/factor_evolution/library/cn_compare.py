"""Pair by signal, entry and valuation. Keep candidate-pool effects separate from deployment."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.incremental import Account, compare, holm, summary
from ..expression.contracts import digest
from ..expression.research import file_hash
from .cn_seed import PLAN
from .cn_walk import LIMITS, walk
from .hs300 import read, write
from .race import winner
from .study import FOLDS

REPORT = Path("reports/cn_seed_v1.json")
DAILY = Path("reports/cn_seed_daily.csv")
NAMES = ("S1", "S2", "S3", "nested", "rolling", "union", "fixed")
BASES = ("base", "self3", "self10")


def paired(a, b):
    def wrapper(x):
        return Account(x, None, [], [], "same-fold-dates")

    result = compare(wrapper(a), wrapper(b))
    del result["control"], result["treatment"]
    result["identical"] = a.equals(b)
    result["days_changed"] = int(((a.net_bp - b.net_bp).abs() > 1e-10).sum())
    return result


def decomposition(daily):
    sums = {
        k: dict(**summary(x), fee10=float((x.gross_bp - 10 * x.traded).mean()))
        for k, x in daily.items()
    }
    pairs = {}
    for suffix in ("", "_basket"):
        for a, b in (
            ("S1", "S2"),
            ("S1", "S3"),
            ("S2", "S3"),
            ("nested", "S3"),
            ("S3", "rolling"),
            ("S2", "nested"),
            ("S3", "union"),
            ("S3", "fixed"),
            ("S2", "fixed"),
        ):
            pairs[b + suffix + "-" + a + suffix] = paired(daily[a + suffix], daily[b + suffix])
        holm([pairs[k + suffix + "-" + j + suffix] for j, k in combinations(NAMES[:3], 2)])
    for a in BASES:
        for k in NAMES:
            pairs[k + "-" + a] = paired(daily[a], daily[k])
    return {"metrics": sums, "contrasts": pairs}


def validate(out, doc):
    if (
        read(PLAN) != doc["config"]
        or digest(
            [
                doc["screen_key"],
                doc["versions"],
                doc["choices"],
                read(Path("reports/cn36_v1.json"))["manifest"]["task"],
            ]
        )
        != doc["uid"]
    ):
        raise ValueError("Roster changed")
    for p, h in doc["files"].items():
        if file_hash(out / p) != h:
            raise ValueError(f"Account drift: {p}")
    train = read(out.parent / "training.json")["folds"]
    details = {}
    for name, _, _ in FOLDS:
        f = doc["choices"][name]
        info = read(out / name / "decision.json")
        if not f["last_signal"] < f["valuation"] < f["first_test"]:
            raise ValueError("Purging failed")
        details[name] = {}
        for k in NAMES:
            item = doc["folds"][name][k]
            fit = item["fit"]
            seats = f["policies"][k]
            members = seats["members"]
            expected = {(x, w) for x in members for w in (1, 3, 10)}
            if (
                digest(fit) != digest(info[k])
                or len(set(members)) != 6
                or not set(members) <= set(seats["roster"])
                or len(fit["trials"]) != 3
                or fit["winner"] != winner(fit["trials"])
                or {(x, w) for _, x, w in fit["ranked"]} != expected
                or any(fit["budget"]["charged"][u] != v for u, v in LIMITS.items())
            ):
                raise ValueError("Decision not reconciled")
            base = pd.read_parquet(out / name / "fit_control/daily.parquet")
            for trial in fit["trials"]:
                p = (
                    out
                    / name
                    / "fit"
                    / (trial["parent"] + "_" + str(trial["window"]))
                    / "daily.parquet"
                )
                daily = pd.read_parquet(p)
                if (
                    not base.index.equals(daily.index)
                    or str(daily.valuation.max().date()) != f["valuation"]
                    or abs((daily.net_bp - base.net_bp).mean() - trial["net"]) > 1e-9
                ):
                    raise ValueError("Training drift")
            edges = {
                a + "|" + b: train[name]["pairs"][a + "|" + b]["abs"]
                for a, b in combinations(sorted(members), 2)
            }
            details[name][k] = {
                "peak_pair": max(edges, key=edges.get),
                "mean_abs": sum(edges.values()) / 15,
                "peak": max(edges.values()),
                "limit": seats["limit"],
            }
        if not np.isclose(details[name]["S3"]["peak"], f["policies"]["S3"]["max_abs"]):
            raise ValueError("Wrong neighbourhood")
    return details


def collect(out, doc):
    curves = {}
    for key in [*BASES, *NAMES, *(k + "_basket" for k in NAMES)]:
        frames = []
        for fold, _, _ in FOLDS:
            mode = "basket" if key.endswith("_basket") else "selected"
            k = key.split("_")[0]
            path = out / fold / k
            if k not in BASES:
                path = path / mode
            df = pd.read_parquet(path / "daily.parquet")
            f = doc["choices"][fold]
            if (
                str(df.index.min().date()) != f["first_test"]
                or str(df.index.max().date()) != f["last_test"]
            ):
                raise ValueError("Test date drift")
            if k not in BASES:
                original = doc["folds"][fold][k][mode]
                original = original["treatment"] if mode == "selected" else original
                if summary(df) != original:
                    raise ValueError("Daily data differ")
            frames.append(df)
        curves[key] = pd.concat(frames)
        if not curves[key].index.is_unique or not curves[key].index.is_monotonic_increasing:
            raise ValueError("Overlap")
    return curves


def publish():
    out, doc = walk()
    details = validate(out, doc)
    curves = collect(out, doc)
    dates = curves["base"].index
    totals = {
        k: decomposition({a: d.loc[idx] for a, d in curves.items()})
        for k, idx in (
            ("all", dates),
            ("2024", dates[dates.year == 2024]),
            ("2025", dates[dates.year == 2025]),
        )
    }
    daily = curves["base"][["entry", "valuation"]].copy()
    for k, x in curves.items():
        for field in ["gross_bp", "traded", "net_bp"]:
            daily[k + "_" + field] = x[field]
    daily.to_csv(DAILY)
    result = {k: v for k, v in doc.items() if k != "files"}
    result.update(
        status="development_only",
        admissions=[],
        artifacts=str(out),
        totals=totals,
        diagnostics=details,
        daily_sha256=file_hash(DAILY),
        archive_sha256=file_hash(out / "walk.json"),
        screen_sha256=file_hash(out.parent / "training.json"),
        account_files=len(doc["files"]),
    )
    write(REPORT, result)
    return result
