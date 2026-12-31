"""Closed selection -> all-candidate diagnostics -> paired holdout evaluation."""

from collections import Counter

import numpy as np
import pandas as pd
from factor_evolution.library.hs300 import read
from factor_evolution.search.contracts import START
from factor_evolution.search.report import metrics
from fourth.portfolio import Accounts, Panel
from fourth.study import REF
from generation_exposure import scaling

from . import history, race
from .base import (
    CFG,
    LOCAL,
    REPORT,
    check,
    digest,
    file_hash,
    identity,
    inputs,
    measured,
    save_time,
    seal,
    workdb,
)
from .costs import reconcile_model, reprice


def summary(x):
    fields = [
        "buy",
        "sell",
        "public_bp",
        "after_public_bp",
        "stamp_sell_bp",
        "stress_net_bp",
        "legacy_cost_bp",
    ]
    return {
        **metrics(x),
        **{k: float(x[k].mean()) for k in fields},
        "cumulative_bp": float(x.net_bp.sum()),
        "remaining_bp_per_traded": float(x.after_public_bp.sum() / x.traded.sum()),
    }


def paired(a, b):
    check(a.index.equals(b.index))
    result = {}
    for col in ["gross_bp", "net_bp", "after_public_bp", "traded", "stress_net_bp"]:
        diff = b[col] - a[col]
        result[col] = float(diff.mean())
    delta = b.net_bp - a.net_bp
    result["different_days"] = int((delta.abs() > 1e-10).sum())
    result["ci95"] = None
    if result["different_days"]:
        rng = np.random.default_rng(CFG["seed"])
        n = CFG["bootstrap_reps"]
        length = CFG["bootstrap_days"]
        total = np.zeros(n)
        for _, x in delta.groupby(a.fold):
            starts = rng.integers(len(x), size=(n, (len(x) + length - 1) // length))
            loc = (starts[:, :, None] + np.arange(length)).reshape(n, -1)[:, : len(x)] % len(x)
            total += x.to_numpy()[loc].sum(axis=1)
        result["ci95"] = np.quantile(total / len(a), [0.025, 0.975]).tolist()
    return result


def pool_audit(data, fold, name, root, db, verify):
    panel = Panel(data, fold["cut"])
    bank = Accounts(data, panel, START, root / name / "pool", db, verify)
    ref = bank.get(panel.target(None))
    pool = fold["plans"]["pool"]
    rows = []
    for trial in pool["R0"]["rounds"]:
        g = trial["query"]["g"]
        for row in trial["rows"]:
            c = row["child"]
            parent = dict(
                c,
                id=panel.ids[c["alias"]],
                plan_id=row["parent"],
                plan=dict(c["plan"], inputs=[panel.fixed, panel.ids[c["alias"]]], weight=0.2, window=1),
            )
            p = bank.get(panel.target(parent))
            k = bank.get(panel.target(c))
            result = history.pair(bank, ref, p, k)
            picks = {arm: plan["rounds"][g - 1]["seat"] == row["seat"] for arm, plan in pool.items()}
            for arm, yes in picks.items():
                if yes:
                    exact = pool[arm]["rounds"][g - 1]["pair"]
                    check(
                        all(exact[k] == v for k, v in result.items()),
                        "Audit pair differs from funded trial",
                    )
            rows.append(
                dict(
                    fold=name,
                    g=g,
                    seat=row["seat"],
                    action=row["action"],
                    plan=c["plan_id"],
                    **result,
                    **picks,
                )
            )
    return rows, bank.files


def deploy(data, fold, name, root, db, verify, eligible):
    cut, first, stop = fold["cut"], fold["first"], fold["stop"]
    panel = Panel(data, stop)
    bank = Accounts(data, panel, first, root / name / "test", db, verify)
    nodes = {mode + "_" + a: r["winner"] for mode, f in fold["plans"].items() for a, r in f.items()}
    nodes["prior"] = None
    # Post-seal counterfactual check, not a policy. Include all admissible pool candidates.
    for trial in fold["plans"]["pool"]["R0"]["rounds"]:
        for row in trial["rows"]:
            if row["child"]["plan_id"] in eligible:
                nodes["diagnostic_" + str(trial["query"]["g"]) + "_" + row["seat"]] = row["child"]
    exposure = (panel.target(None) * panel.z["vol20"]).sum(axis=1).abs()
    _, scale = scaling(exposure, cut, START)
    keys, curves = {}, {}
    for arm, node in nodes.items():
        target = panel.target(node)
        paths = {
            "dynamic": panel.execute(node, cut, first, "dynamic", 0)[0],
            "common": target.mul(scale, axis=0),
        }
        for policy, t in paths.items():
            k = bank.get(t)
            key = arm + "_" + policy
            keys[key] = k
            if k not in curves:
                pos = pd.read_parquet(bank.folder / k / "positions.parquet")
                curves[k] = reprice(pos, bank.cache[k], data["market"]).assign(fold=name, account=k)
    return {n: curves[k] for n, k in keys.items()}, bank.files


def efficiency(folds, mode, arm, table):
    trials = [r for f in folds.values() for r in f["plans"][mode][arm]["rounds"]]
    pairs = [r["pair"] for r in trials]
    by_fold = [f["plans"][mode][arm] for f in folds.values()]
    receipts = [x["receipt"] for r in trials for x in r["rows"]]
    charge = {k: sum(v["budget"]["charged"][k] for v in by_fold) for k in CFG["budget"]}
    check(charge["model_calls"] == charge["micro_cny"] == 0)
    out = dict(
        attempts=len(trials),
        charged=charge,
        admitted=sum(p["accepted"] for p in pairs),
        winners=[(v["winner"] or {}).get("alias", "prior") for v in by_fold],
        selected=[r["seat"] for r in trials],
        changed=sum(r["seat"] != r["ref"] for r in trials),
        changed_rank=sum(r["level"] != 0 for r in receipts),
        states=dict(Counter(r["state"] for r in receipts)),
        mean_parent=float(np.mean([p["parent_gain"] for p in pairs])),
        mean_anchor=float(np.mean([p["anchor_gain"] for p in pairs])),
        positive_parent=sum(p["parent_gain"] > 0 for p in pairs),
        beats_both=sum(min(p["parent_gain"], p["anchor_gain"]) > 0 for p in pairs),
    )
    if mode == "pool":
        chosen = table[table[arm]]
        best = table.groupby(["fold", "g"]).anchor_gain.max()
        gap = best - chosen.set_index(["fold", "g"]).anchor_gain
        out.update(
            mean_gap=float(gap.mean()),
            best_hits=int((gap < 1e-10).sum()),
            missed_eligible=int((table.accepted & ~table[arm]).sum()),
        )
    return out


def main(args):
    data, _, cal = inputs()
    grid = race.catalog()
    origin = race.home(grid)
    frozen = read(origin / "sealed.json")
    check(frozen["uid"] == digest(race.spec(grid)))
    folds = frozen["folds"]
    for name, f in folds.items():
        check(tuple(f[k] for k in ("cut", "first", "stop")) == cal[name])
        for mode, plans in f["plans"].items():
            for arm, v in plans.items():
                check(read(origin / name / mode / (arm + ".json")) == v)
    spec = identity("audit", "costs") | dict(decisions=digest(frozen))
    root = LOCAL / "audit" / digest(spec)[:20]
    db = workdb(root)
    table, all_curves, accounts, timing = [], {}, {}, []
    for name, f in folds.items():
        with measured(timing, name + "/pool-audit"):
            rows, receipts = pool_audit(data, f, name, root, db, args.verify)
            table.extend(rows)
            accounts[name + "/pool"] = receipts
        with measured(timing, name + "/deploy"):
            all_curves[name], accounts[name + "/test"] = deploy(
                data, f, name, root, db, args.verify, {r["plan"] for r in rows if r["accepted"]}
            )
        print(name, "complete", flush=True)
    table = pd.DataFrame(table)
    check(len(table) == 54)
    curves = {
        k: pd.concat([v[k] for v in all_curves.values()])
        for k in next(iter(all_curves.values()))
        if not k.startswith("diagnostic_")
    }
    prior = curves["prior_dynamic"]
    ref = pd.read_csv(REF, index_col="signal", parse_dates=["signal", "entry", "valuation"])
    check(
        len(prior) == 479
        and prior.index.is_unique
        and prior[["entry", "valuation"]].equals(ref[["entry", "valuation"]])
    )
    check(np.allclose(prior.net_bp, ref.net_bp, rtol=0, atol=1e-9), "Frozen control mismatch")
    total = {k: summary(x) for k, x in curves.items()}
    split = {name: {k: summary(x) for k, x in f.items()} for name, f in all_curves.items()}
    comparisons = {}
    efficiency_data = {}
    for mode in CFG["modes"]:
        for arm in folds[name]["plans"][mode]:
            key = mode + "_" + arm
            efficiency_data[key] = efficiency(folds, mode, arm, table)
            for path in ["common", "dynamic"]:
                k = key + "_" + path
                comparisons[k] = dict(
                    vs_prior=paired(prior, curves[k]),
                    vs_R0=paired(curves[mode + "_R0_" + path], curves[k]),
                )
    output = dict(
        spec=spec,
        totals=total,
        folds=split,
        comparisons=comparisons,
        efficiency=efficiency_data,
        costs=dict(
            model_paid_cny=reconcile_model([], []),
            model_calls=0,
            commission=None,
            impact=None,
            borrow=None,
            compute_cny=None,
            fees_bp=CFG["fees_bp"],
        ),
        audit_pairs=len(table),
        extra_vs_R0=len(table) - int(table.R0.sum()),
        any_eligible=int(table.accepted.sum()),
        accounts=accounts,
    )
    seal(root / "results.json", output)
    db.close()
    save_time(root, timing, args.verify)
    table.to_csv(REPORT / "pool.csv", index=False, encoding="utf-8-sig")
    pd.concat(
        {
            fold_name + "_" + k: x
            for fold_name, group in all_curves.items()
            for k, x in group.items()
            if k.startswith("diagnostic_")
        },
        names=["strategy", "signal"],
    ).to_csv(REPORT / "eligible.csv", encoding="utf-8-sig")
    pd.concat(curves, names=["strategy", "signal"]).to_csv(REPORT / "daily.csv", encoding="utf-8-sig")
    files = {k: file_hash(REPORT / k) for k in ["choices.csv", "pool.csv", "daily.csv", "eligible.csv"]}
    seal(REPORT / ("results-" + digest(spec)[:20] + ".json"), output | {"files": files})
    print(root, total["loop_R0_dynamic"], efficiency_data["pool_R1"])
