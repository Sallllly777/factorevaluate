"""Freeze all three training decisions before opening any forward accounts."""

from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ...expression.contracts import digest
from ...expression.research import file_hash
from ...library.hs300 import read
from ...library.portfolios import recipe
from ...library.records import connect
from ...library.registry import Library
from ...library.study import panel_hash
from ..accounts import Bank
from ..contracts import LIMITS, START, manifest, training_view
from ..experiment import run_arms, seal
from ..report import metrics, paired
from ..seeds import load_seeds, seed_source
from .engine import evolve
from .materialize import Market, ensure

SPEC = Path("design/three_generations_v1.json")
HOME = Path(".local/library/three_generations")
REPORT = Path("reports/three_generations_v1.json")
ARMS = ("P1", "P2")
CONTROL = Path("reports/inner_evolution_daily.csv")


def info(data, src):
    cfg = read(SPEC)
    if (
        cfg["version"] != "cn-three@1"
        or cfg["limits"] != LIMITS
        or cfg["weight"] != 0.2
        or cfg["fee_bp"] != 5
        or cfg["anchor"] != "cap02"
        or cfg["fixed"] != "cord10"
        or list(cfg["arms"]) != list(ARMS)
        or cfg["sample"] != "historical_only"
    ):
        raise ValueError("Protocol mismatch")
    base = Path(__file__).resolve().parents[2]
    paths = [*base.rglob("*.py")]
    return {
        "config": cfg,
        "legacy": manifest(),
        "snapshot": src["snapshot"],
        "screen": src["screen_key"],
        "task": data["task"].id,
        "control": file_hash(CONTROL),
        "modules": {p.relative_to(base).as_posix(): file_hash(p) for p in sorted(paths)},
    }


def train(data, src, calendar, market, lib, db, uid, folder, cfg):
    folds = {}
    for name, (cut, first, stop) in calendar.items():
        if first is None:
            continue
        path = folder / name
        valuation = src["choices"][name]["valuation"]
        seeds = load_seeds(src, name, valuation)
        view = training_view(data, cut, valuation)
        bank = Bank(data, path / "train", uid + name, START, cut)
        _, static = run_arms(data, src, name, cut, db, uid, bank, path / "static", ["P1"])
        arms = {}
        for arm in (*ARMS, "feedback"):
            fit = evolve(lib, db, uid, arm, name, bank, seeds, view, market, cfg, path / arm)
            arms[arm] = fit
            print(
                name,
                arm,
                [(r["selected"], r["trial"]["reasons"] if r["trial"] else None) for r in fit["rounds"]],
                flush=True,
            )
        if arms["P1"]["rounds"][0]["candidates"] != arms["P2"]["rounds"][0]["candidates"]:
            raise ValueError("Different initial generations")
        cap = data["ids"]["cap02"]
        plans = {
            "base": None,
            "fixed": recipe([cap, data["ids"]["CORD20"]], window=10),
            "static": static["P1"]["plan"],
            "self3": recipe([cap, cap], window=3),
        }
        for arm, fit in arms.items():
            plans[arm] = fit["node"]["plan"] if fit["node"] else None
        folds[name] = {
            "cut": cut,
            "start": first,
            "stop": stop,
            "valuation": valuation,
            "arms": arms,
            "plans": plans,
            "static": static["P1"],
            "train": bank.files,
        }
        seal(path / "submitted.json", folds[name])
    if len(folds) != 3:
        raise ValueError("Expected three folds")
    seal(folder / "freeze.json", folds)
    return folds


def summary(curves):
    return {
        "metrics": {k: metrics(v) for k, v in curves.items()},
        "comparisons": {
            a + "-" + b: paired(curves[b], curves[a])
            for a in (*ARMS, "feedback")
            for b in ("base", "fixed", "static", "self3") + (("P1",) if a == "P2" else ())
        },
    }


def holdout(data, market, uid, path, fold):
    bank = Bank(data, path / "test", uid + path.name, fold["start"], fold["stop"])
    # Only surviving, frozen winners are scored forward. Direct-parent paths are attribution only.
    shadows = {}
    for arm, fit in fold["arms"].items():
        winner = fit["node"]
        if winner is None:
            continue
        current = winner
        lineage = []
        for r in reversed(fit["rounds"]):
            if not r["trial"] or not r["trial"]["accepted"] or r["selected"] != winner["alias"]:
                continue
            key = r["selected"]
            p = r["before"][key]
            if current != r["after"][key] or current["origin"] != p["plan_id"]:
                raise ValueError("Invalid lineage")
            ensure(market, bank, current)
            row = next(v for v in r["candidates"] if v["seat"] == key)
            if panel_hash(bank.scores[current["id"]].iloc[: fold["cut"]]) != row["score_hash"]:
                raise ValueError("History changed after extension")
            ensure(market, bank, p)
            lineage.append(
                {
                    "g": r["generation"],
                    "seat": key,
                    "delta": paired(bank.compute(p["plan"]), bank.compute(current["plan"])),
                }
            )
            current = p
        if current["depth"] != 0:
            raise ValueError("Incomplete parent chain")
        shadows[arm] = {
            "lineage": lineage,
            "vs_seed": paired(bank.compute(current["plan"]), bank.compute(winner["plan"])),
        }
    curves = {k: bank.compute(p) for k, p in fold["plans"].items()}
    fold.update(test=bank.files, outcome=summary(curves), attribution=shadows)
    return curves


def combine(curves):
    total = {k: pd.concat([c[k] for c in curves.values()]) for k in next(iter(curves.values()))}
    df = total["base"][["entry", "valuation"]].copy()
    for k, x in total.items():
        for field in (
            "gross_bp",
            "traded",
            "net_bp",
            "industry_l1",
            "size_z",
            "blocked_buy",
            "blocked_sell",
        ):
            df[k + "_" + field] = x[field]
    df["fold"] = pd.concat([pd.Series(f, index=c["base"].index) for f, c in curves.items()])
    old = pd.read_csv(CONTROL, index_col="signal", parse_dates=["signal", "entry", "valuation"])
    if (
        len(df) != 479
        or not df.index.is_unique
        or not df[["entry", "valuation"]].equals(old[["entry", "valuation"]])
    ):
        raise ValueError("Calendar mismatch")
    for k, alias in [("fixed", "cord10"), ("static", "P1"), ("base", "base"), ("self3", "self3")]:
        for field in ("gross_bp", "traded", "net_bp"):
            np.testing.assert_allclose(
                df[k + "_" + field], old[alias + "_" + field], rtol=0, atol=1e-9, equal_nan=False
            )
    return df, summary(total)


def run(*, independent=False):
    start = perf_counter()
    data, src, calendar = seed_source()
    spec = info(data, src)
    uid = digest(spec)
    root = HOME / uid[:20]
    seal(root / "inputs.json", spec)
    market = Market(data)
    with (
        Library(":memory:" if independent else root / "formulas.sqlite3", data["task"]) as lib,
        closing(connect(":memory:" if independent else root / "research.sqlite3")) as db,
    ):
        folds = train(data, src, calendar, market, lib, db, uid, root, spec["config"])
        audit = lib.audit()
    print("All choices frozen", uid, flush=True)
    curves = {k: holdout(data, market, uid, root / k, f) for k, f in folds.items()}
    df, outcome = combine(curves)
    return {
        "study": uid,
        "inputs": spec,
        "folds": folds,
        "archive": str(root),
        "audit": audit,
        "outcome": outcome,
        "seconds": perf_counter() - start,
        "confirmation": "pending",
    }, df
