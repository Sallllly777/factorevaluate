"""Reproduce the historical baseline first. Freeze allocation before fitting accounts."""

from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..expression.contracts import digest
from ..library.budget import Budget
from ..library.hs300 import read, write
from ..library.portfolios import recipe
from ..library.race import winner
from ..library.records import connect
from .accounts import Bank, contrast
from .contracts import ARMS, HOME, LIMITS, START, STRATEGIES, manifest
from .policies import allocate
from .seeds import LEGACY, OLD_DAILY, seed_source
from .tables import next_table, screen_arm


def seal(path, value):
    if path.exists():
        if digest(read(path)) != digest(value):
            raise ValueError(f"Frozen evidence changed: {path}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        write(path, value)


def fit(bank, meter, table, decision):
    if decision["table_id"] != table["identity"]:
        raise ValueError("Unmatched candidate set")
    rows = {r["key"]: r for r in table["rows"]}
    trials = []
    for i, choice in enumerate(decision["selected"]):
        row = rows[choice["key"]]
        base = bank.charged(meter, f"{i}/control", None)
        leg = bank.charged(meter, f"{i}/variant", row["plan"])
        evidence = contrast(base, leg, bank.context)
        trials.append(
            dict(
                **choice,
                plan=row["plan"],
                plan_id=row["plan_id"],
                net=evidence["net"],
                evidence=evidence,
            )
        )
    best = winner(trials)
    status = meter.status()
    if status["charged"] != {**LIMITS, "accounts": 2 * len(trials)} or any(status["reserved"].values()):
        raise ValueError("Incorrect charge")
    return {
        "allocation": decision,
        "trials": trials,
        "winner": best["key"] if best else None,
        "plan": best["plan"] if best else None,
        "budget": status,
    }


def run_arms(data, source, fold, cut, db, uid, train, root, arms):
    tables = {}
    decisions = {}
    meters = {}
    for arm in arms:
        cohort = arm if arm in ARMS else "rolling"
        meters[arm] = Budget(db, uid, arm, fold, LIMITS)
        table = screen_arm(data, source, fold, cut, cohort, meters[arm])
        tables[arm] = table
        decisions[arm] = allocate(table, "P1" if arm in ARMS else arm)
    if "P2" in arms and len({v["table_id"] for v in decisions.values()}) != 1:
        raise ValueError("Unequal inputs")
    seal(root / "allocations.json", decisions)
    result = {k: fit(train, meters[k], tables[k], decisions[k]) for k in arms}
    seal(root / "frozen.json", result)
    return tables, result


def validate_reproduction(ref, old, fold, tables, result, curves):
    errors = {}
    for arm in result:
        prior = ref["folds"][fold]["rolling" if arm == "P1" else arm]["fit"]
        trials = result[arm]["trials"]
        if [(t["parent"], t["window"]) for t in trials] != [
            (t["parent"], t["window"]) for t in prior["trials"]
        ] or result[arm]["plan"] != (prior["winner"]["plan"] if prior["winner"] else None):
            raise ValueError("Training decision drift")
        ic = {(k, n): v for v, k, n in prior["ranked"]}
        err = max(abs(x["delta_ic"] - ic[x["parent"], x["window"]]) for x in tables[arm]["rows"])
        errors[arm + "_screen"] = err
        errors[arm + "_fit"] = max(
            abs(x["net"] - y["net"]) for x, y in zip(trials, prior["trials"], strict=True)
        )
    for k, x in curves.items():
        alias = "rolling" if k == "P1" else k
        expected = old.loc[x.index]
        if not x[["entry", "valuation"]].equals(expected[["entry", "valuation"]]):
            raise ValueError("Different valuation dates")
        for f in ("gross_bp", "traded", "net_bp"):
            diff = (x[f] - expected[alias + "_" + f]).abs()
            if not np.isfinite(diff.values).all():
                raise ValueError("Unknown daily difference")
            errors[k + "_" + f] = float(diff.max())
    if max(errors.values()) > 1e-9:
        raise ValueError(f"Reproduction failed: {errors}")
    return errors


def replay_legacy(data, source, fold, cut, db, uid, train, test, folder, ref, old):
    tables, fit_rows = run_arms(data, source, fold, cut, db, uid, train, folder, ARMS)
    cap = data["ids"]["cap02"]
    curves = {"base": test.compute(None)}
    for n in (3, 10):
        curves[f"self{n}"] = test.compute(recipe([cap, cap], window=n))
    for k, row in fit_rows.items():
        curves[k] = test.compute(row["plan"])
        members = [v["id"] for v in tables[k]["parents"].values()]
        curves[k + "_basket"] = test.compute(recipe(members, "basket"))
    errors = validate_reproduction(ref, old, fold, tables, fit_rows, curves)
    seal(folder / "screen.json", tables)
    return {
        "errors": errors,
        "days": len(curves["base"]),
        "winners": {k: v["winner"] for k, v in fit_rows.items()},
        "tables": {k: v["identity"] for k, v in tables.items()},
    }


def run(compare=True):
    started = perf_counter()
    info = manifest()
    data, src, calendar = seed_source()
    info.update(snapshot=src["snapshot"], experiment=src["experiment"], screen_key=src["screen_key"])
    uid = digest(info)
    root = HOME / uid[:20]
    seal(root / "inputs.json", info)
    ref = read(LEGACY)
    old = pd.read_csv(OLD_DAILY, parse_dates=["signal", "entry", "valuation"], index_col="signal")
    banks = {}
    reproduction = {}
    records = {}
    curves = {}
    with closing(connect(root / "research.sqlite3")) as db:
        for fold, (cut, first, stop) in calendar.items():
            if first is None:
                continue
            folder = root / fold
            train = Bank(data, folder / "train", uid + fold, START, cut)
            test = Bank(data, folder / "test", uid + fold, first, stop)
            banks[fold] = (train, test)
            reproduction[fold] = replay_legacy(
                data, src, fold, cut, db, uid, train, test, folder / "baseline", ref, old
            )
            print("Reproduced", fold, max(reproduction[fold]["errors"].values()), flush=True)
        dates = pd.concat([t.cache["base"] for _, t in banks.values()]).index
        if not dates.equals(old.index) or not dates.is_unique or len(dates) != 479:
            raise ValueError("Test calendar changed")
        future = next_table(data, src, calendar["next"][0], db, uid)
        seal(root / "diagnostics.json", future)
        seal(root / "baseline.json", reproduction)
        if compare:
            for fold, (train, test) in banks.items():
                folder = root / fold / "allocation"
                tables, result = run_arms(
                    data, src, fold, calendar[fold][0], db, uid, train, folder, STRATEGIES
                )
                table = tables["P1"]
                seal(folder / "table.json", table)
                cap = data["ids"]["cap02"]
                plans = {
                    "base": None,
                    "self3": recipe([cap, cap], window=3),
                    "self10": recipe([cap, cap], window=10),
                    "cord10": recipe([cap, data["ids"]["CORD20"]], window=10),
                }
                plans.update({k: v["plan"] for k, v in result.items()})
                daily = {k: test.compute(p) for k, p in plans.items()}
                reproduction[fold] = dict(
                    **reproduction[fold],
                    rolling=validate_reproduction(
                        ref, old, fold, {"P1": table}, {"P1": result["P1"]}, {"P1": daily["P1"]}
                    ),
                )
                records[fold] = {
                    "test_start": src["choices"][fold]["first_test"],
                    "test_end": src["choices"][fold]["last_test"],
                    "valuation": src["choices"][fold]["valuation"],
                    "last_signal": src["choices"][fold]["last_signal"],
                    "train_days": calendar[fold][0] - START,
                    "members": list(table["parents"]),
                    "table": table,
                    "arms": result,
                    "plans": plans,
                }
                curves[fold] = daily
                print("Winners", fold, {k: v["winner"] for k, v in result.items()}, flush=True)
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Journal damaged")
    accounts = {
        f: {kind: b.files for kind, b in zip(("train", "test"), pair, strict=True)}
        for f, pair in banks.items()
    }
    runtime = {
        "seconds": perf_counter() - started,
        "new_accounts": sum(b.created for pair in banks.values() for b in pair),
        "replay_seconds": sum(b.seconds for pair in banks.values() for b in pair),
    }
    result = {
        "study_id": uid,
        "inputs": info,
        "artifacts": str(root),
        "reproduction": reproduction,
        "development": future,
        "folds": records,
        "accounts": accounts,
        "status": "historical_only",
        "confirmation": "pending",
        "admissions": [],
        "runtime": runtime,
    }
    if not compare:
        write(Path("reports/inner_reproduction_v1.json"), result)
    return result, curves
