"""4D protocol. Fit, seal every deployment, then open held-out accounts."""

from pathlib import Path

import numpy as np
import pandas as pd

from factor_evolution.expression.contracts import digest
from factor_evolution.expression.research import file_hash
from factor_evolution.library.evolution import gate
from factor_evolution.library.hs300 import read
from factor_evolution.library.records import Records
from factor_evolution.library.registry import Library
from factor_evolution.library.study import panel_hash
from factor_evolution.search.contracts import LIMITS, START
from factor_evolution.search.experiment import seal
from factor_evolution.search.generations.study import info
from factor_evolution.search.report import metrics, paired
from factor_evolution.search.seeds import load_seeds, seed_source

from .evidence import Fault, record_hashes
from .evolve import evolve
from .portfolio import Accounts, Panel

CONFIG = Path("design/fourth_v1.json")
HOME = Path(".local/library/inner_evolution/fourth")
REF = Path("reports/three_generations_exposure.csv")


def manifest(data, src):
    cfg = read(CONFIG)
    if (
        cfg["fee"] != 5
        or cfg["budget"] != LIMITS
        or cfg["sample"] != "historical_only"
        or cfg["execution"] != {"band": 0.05, "vol_window": 20, "max_size": 1}
        or cfg["version"] != "cn-4d@1"
    ):
        raise ValueError("Unknown protocol")
    tools = Path("tools")
    files = [
        *tools.joinpath("fourth").glob("*.py"),
        tools / "generation_buffer.py",
        tools / "generation_exposure.py",
    ]
    return {
        "config": cfg,
        "reference": file_hash(REF),
        "legacy": info(data, src),
        "code": {p.as_posix(): file_hash(p) for p in files},
    }


def tune(bank, node, band):
    # Two separately reported execution trials, no feedback to formula selection.
    keys = []
    for b in (0, band):
        target, _ = bank.panel.execute(node, bank.panel.stop, START, "dynamic", b)
        keys.append(bank.get(target))
    delta = bank.pair(*keys)
    return {"keys": keys, "delta": delta, "band": band if delta["net"] > 0 and delta["cost"] < 0 else 0}


def fit(data, src, name, cut, store, lib, root, cfg, fault, verify):
    valuation = src["choices"][name]["valuation"]
    seeds = load_seeds(src, name, valuation)
    p = Panel(data, cut)
    if str(data["mask"].index[cut + 1].date()) != valuation or cut <= START:
        raise ValueError("Invalid valuation clock")
    bank = Accounts(data, p, START, root / "train", store.db, verify)
    arms = {}
    for arm in cfg["arms"]:
        arms[arm] = evolve(
            lib, store, store.task, cfg, name, arm, bank, seeds, valuation, root / arm, fault, verify
        )
        print(
            name,
            arm,
            [(r["seat"], (r["trial"] or {}).get("outcome")) for r in arms[arm]["rounds"]],
            flush=True,
        )
    nodes = {k: f["winner"] for k, f in arms.items()}
    nodes["fixed"] = None
    costs = {k: tune(bank, n, cfg["execution"]["band"]) for k, n in nodes.items()}
    plans = {k: [k, "dynamic", costs[k]["band"]] for k in arms}
    plans.update(
        fixed=["fixed", "raw", 0],
        prior=["fixed", "dynamic", 0],
        constant=["fixed", "constant", 0],
        prior_cost=["fixed", "dynamic", costs["fixed"]["band"]],
        raw_search=["full", "raw", 0],
        no_position=["full", "raw", costs["full"]["band"]],
        no_cost=["full", "dynamic", 0],
        search_constant=["full", "constant", costs["full"]["band"]],
    )
    # The execution-policy development pairs are separate from the formula allowance.
    result = {
        "execution_accounts": 2 * len(costs),
        "cut": cut,
        "valuation": valuation,
        "arms": arms,
        "nodes": nodes,
        "costs": costs,
        "plans": plans,
        "receipts": bank.files,
        "protocol": bank.protocol,
        "signals": {k: panel_hash(p.score(n)) for k, n in nodes.items()},
    }
    seal(root / "deployment.json", result)
    return result


def report(curves):
    totals = {k: metrics(x) for k, x in curves.items()}
    for k, x in curves.items():
        totals[k]["net_per_gross_bp"] = float(x.net_bp.sum() / (x.long + x.short).sum())
        totals[k]["cumulative_bp"] = float(x.net_bp.sum())
    diffs = {"full-" + k: paired(x, curves["full"]) for k, x in curves.items() if k != "full"}
    for a, b in [
        ("prior", "fixed"),
        ("prior", "constant"),
        ("prior_cost", "prior"),
        ("no_cost", "prior"),
        ("raw_search", "fixed"),
        ("no_cost", "raw_search"),
    ]:
        diffs[a + "-" + b] = paired(curves[b], curves[a])
    return {"metrics": totals, "deltas": diffs}


def deploy(data, f, first, stop, root, store, verify):
    p = Panel(data, stop)
    p.labels = None
    for k, n in f["nodes"].items():
        if panel_hash(p.score(n).iloc[: f["cut"]]) != f["signals"][k]:
            raise ValueError("Score prefix changed with future data")
    bank = Accounts(data, p, first, root / "test", store.db, verify)
    outcomes = {}
    curves = {}
    for k, (source, mode, b) in f["plans"].items():
        target, scale = p.execute(f["nodes"][source], f["cut"], first, mode, b)
        key = bank.get(target)
        curves[k] = bank.cache[key]
        outcomes[k] = {"key": key, "scale": scale}
    result = dict(plans=outcomes, protocol=bank.protocol, receipts=bank.files, **report(curves))
    seal(root / "evaluation.json", result)
    return result, curves


def combine(curves):
    all_days = {k: pd.concat([v[k] for v in curves.values()]) for k in next(iter(curves.values()))}
    ref = pd.read_csv(REF, index_col="signal", parse_dates=["signal", "entry", "valuation"])
    df = all_days["fixed"][["entry", "valuation"]].copy()
    if not df.equals(ref[["entry", "valuation"]]) or not df.index.is_unique or len(df) != 479:
        raise ValueError("Calendar mismatch")
    for k, col in [("fixed", "fixed_net"), ("prior", "net_bp")]:
        if not np.allclose(all_days[k].net_bp, ref[col], rtol=0, atol=1e-9):
            raise ValueError("Frozen benchmark changed")
    df["fold"] = pd.concat([pd.Series(k, index=f["fixed"].index) for k, f in curves.items()])
    daily = pd.concat(
        [
            df,
            *[
                v[["gross_bp", "traded", "net_bp", "long", "short"]].add_prefix(k + "_")
                for k, v in all_days.items()
            ],
        ],
        axis=1,
    )
    return report(all_days), daily


def run(verify=False, fault=None):
    fault = fault or Fault()
    data, src, calendar = seed_source()
    spec = manifest(data, src)
    cfg = spec["config"]
    uid = digest(spec)
    root = HOME / uid[:24]
    if verify and not (root / "results.json").exists():
        raise ValueError("No frozen run for these sources")
    seal(root / "inputs.json", spec)
    print("Study", uid, flush=True)
    with (
        Records(root / "evidence.sqlite3", uid) as store,
        Library(root / "formulas.sqlite3", data["task"]) as lib,
    ):
        db = store.db
        db.execute("CREATE TABLE IF NOT EXISTS runtime(scope,key,time,seconds,state)")
        folds = {}
        for name, (cut, first, stop) in calendar.items():
            if first is not None:
                folds[name] = fit(data, src, name, cut, store, lib, root / name, cfg, fault, verify)
        seal(root / "freeze.json", folds)
        fault("frozen")
        audit = lib.audit()
        curves = {}
        tests = {}
        for name, f in folds.items():
            _, first, stop = calendar[name]
            tests[name], curves[name] = deploy(data, f, first, stop, root / name, store, verify)
            print("Replayed", name, flush=True)
        totals, df = combine(curves)
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Evidence store damaged")
        receipts = sum(len(v["receipts"]) for v in [*folds.values(), *tests.values()])
        result = {
            "study": uid,
            "spec": spec,
            "archive": str(root),
            "folds": folds,
            "tests": tests,
            "totals": totals,
            "accounts": receipts,
            "registry": audit,
            "records": record_hashes(db),
            "ledger": digest([list(x) for x in db.execute("SELECT * FROM journal ORDER BY seq")]),
            "confirmation": gate({}, None),
            "admissions": [],
        }
        seal(root / "results.json", result)
        return result, df
