"""Two distinct estimands: fresh-start matched opportunities and continuous actual arm P&L."""

import sqlite3
from contextlib import closing
from decimal import Decimal

import numpy as np
import pandas as pd
from expand52 import OUT, ROOT, periods, simulate
from fe_memory.audit import paired, summary
from fe_memory.base import check, digest, inputs, read, seal
from fourth.portfolio import Panel
from live52 import DB, check_row, fees, load_jobs
from prompts52 import packets, resolve
from protocol import parse


def load_receipts():
    jobs = load_jobs()
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        rows = [parse(x[0]) for x in db.execute("SELECT receipt FROM calls ORDER BY rowid")]
        batches = list(db.execute("SELECT first,last,change FROM batches ORDER BY first"))
        bills = [parse(x[0]) for x in db.execute("SELECT record FROM settlements")]
    check(len(rows) == len(jobs), "Incomplete paid replay")
    for r, j in zip(rows, jobs, strict=True):
        check_row(r, j)
    out = fees(rows)
    out.update(source="deepseek", completed=len(rows), cash_paid_cny=None)
    last = 0
    changes = []
    for a, b, change in batches:
        if a != last:
            break
        changes.append(parse(change))
        last = b
    if last == len(rows):
        out["exclusive_balance_change"] = {
            k: str(sum(Decimal(x[k]) for x in changes))
            for k in ("debit_cny", "credit_debit_cny", "cash_debit_cny")
        }
        out["matched"] = all(x["matches_tariff"] for x in changes)
    if bills:
        out["cash_paid_cny"] = bills[0]["cash"]
    return {r["task"]: r for r in rows[1:]}, out


def decisions(locked, live=None):
    arms = {k: {} for k in ["B0", "R1", "R2a", "R2b"] + (["L0", "L1"] if live is not None else [])}
    for t, f in locked.items():
        for k, v in f["rules"].items():
            arms[k][t] = v
        if live is not None:
            for k in ("L0", "L1"):
                # A failure/abstention delegates to retention. No request on an empty slate.
                arms[k][t] = resolve(live[t + "." + k], f["rows"], None) if f["rows"] else None
    return arms


def describe(table):
    return dict(
        cases=len(table),
        periods=int(table.t.nunique()),
        parents=int(table.seat.nunique()),
        plans=int(table.plan.nunique()),
        positive=int((table.delta > 1e-10).sum()),
        negative=int((table.delta < -1e-10).sum()),
        positive_periods=int(table.loc[table.delta > 1e-10, "t"].nunique()),
    )


def run(stage, loaded=None):
    locked = read(ROOT / "locked.json")
    folds = locked["record"]
    qualified = read(ROOT / "qualified.json")
    check(
        digest(qualified) == locked["qualified"]
        and digest(read(ROOT / "design.json")) == locked["design"]
    )
    jobs = [
        dict(task=t + "." + arm, packet=p)
        for t, f in folds.items()
        if f["rows"]
        for arm, p in packets(f["rows"], t)
    ]
    check(digest(jobs) == locked["jobs"] and jobs == read(ROOT / "jobs.json"))
    live, costs = (None, None) if stage == "cases" else load_receipts()
    choices = decisions(folds, live)
    seal(ROOT / (stage + "_picks.json"), dict(choices=choices, digest=digest(locked)))
    data, src, cal = loaded or inputs()
    check(digest(periods(cal)) == digest(read(ROOT / "design.json")["periods"]))
    idx = data["mask"].index
    p = Panel(data, max(v[-1] for v in cal.values()))
    targets = {}

    def target(fold, node):
        ident = (fold, node["plan_id"] if node else None)
        if ident not in targets:
            cut, a, b = cal[fold]
            targets[ident] = p.execute(node, cut, a, "dynamic", 0)[0].iloc[a:b].copy()
        return targets[ident]

    def unit(fold, node, a, b):
        start = cal[fold][1]
        return target(fold, node).iloc[a - start : b - start]

    cases = []
    if stage == "cases":
        for t, f in folds.items():
            base = None
            for r in qualified[t]:
                a, b, fold = f["first"], f["stop"], f["fold"]
                if base is None:
                    base = simulate(data, p, unit(fold, None, a, b), a, b, True)
                c = simulate(data, p, unit(fold, r["node"], a, b), a, b, True)
                delta = float((c.net_bp - base.net_bp).mean())
                cases.append(
                    dict(
                        t=t,
                        first=str(idx[a].date()),
                        last_valuation=str(idx[b + 1].date()),
                        days=b - a,
                        seat=r["seat"],
                        action=r["action"],
                        parameter=r["parameter"],
                        plan=r["id"],
                        family=r["node"]["family"],
                        training_net=r["anchor_gain"],
                        shortlist=r["id"] in [x["id"] for x in f["rows"]],
                        delta=delta,
                        net=float(c.net_bp.mean()),
                        prior=float(base.net_bp.mean()),
                        gross_delta=float((c.gross_bp - base.gross_bp).mean()),
                        public_delta=float((c.after_public_bp - base.after_public_bp).mean()),
                        stress_delta=float((c.stress_net_bp - base.stress_net_bp).mean()),
                        label="win" if delta > 1e-10 else "loss" if delta < -1e-10 else "tie",
                    )
                )
        table = pd.DataFrame(cases)
        seal(ROOT / "labels.json", cases)
        table.to_csv(OUT / "cases.csv", index=False)
    else:
        table = pd.DataFrame(read(ROOT / "labels.json"))
    sub = table.loc[table.shortlist]
    result = dict(
        locked=digest(locked),
        snapshot=src["snapshot"],
        pool=describe(table),
        shortlist=describe(sub),
        fees=costs,
        arms={},
    )
    print(result["pool"], result["shortlist"], flush=True)
    paths = {}
    detail = []
    ref = pd.read_csv("reports/llm_v1/controls/daily.csv")
    ref = ref.loc[(ref["mode"] == "locked") & (ref.sizing == "dynamic") & (ref.strategy == "B0")]
    for arm, policy in choices.items():
        segments = []
        logs = []
        for fold, (_, a, b) in cal.items():
            pieces = []
            for t, f in folds.items():
                if f["fold"] != fold:
                    continue
                key = policy[t]
                opt = next((r for r in f["rows"] if r["id"] == key), None)
                check(not key or opt)
                pieces.append(unit(fold, opt["node"] if opt else None, f["first"], f["stop"]))
                slate = sub[sub.t == t]
                delta = float(slate.loc[slate.plan == key, "delta"].item()) if key else 0.0
                row = dict(
                    arm=arm,
                    period=t,
                    pick=key,
                    seat=opt["seat"] if opt else "KEEP",
                    net_delta_fresh=delta,
                    replace=bool(key),
                    correct=delta > 1e-10,
                    wrong=delta < -1e-10,
                    missed=not key and bool((slate.delta > 1e-10).any()),
                )
                if arm in ("L0", "L1") and f["rows"]:
                    rec = live[t + "." + arm]
                    row.update(api=rec["state"], action=rec["decision"]["action"])
                logs.append(row)
            path = pd.concat(pieces)
            check(path.index.equals(idx[a:b]))
            segments.append(simulate(data, p, path, a, b, True).assign(fold=fold))
        x = paths[arm] = pd.concat(segments)
        check(len(x) == 479 and x.index.is_unique)
        if arm == "B0":
            check(list(ref.signal) == list(x.index.strftime("%Y-%m-%d")))
            for k in ["gross_bp", "traded", "net_bp", "after_public_bp"]:
                check(np.allclose(x[k], ref[k], rtol=0, atol=1e-9), "5C.1 parity " + k)
        for r in logs:
            f = folds[r["period"]]
            dates = idx[f["first"] : f["stop"]]
            r["net_delta_path"] = float(
                (x.loc[dates, "net_bp"] - paths["B0"].loc[dates, "net_bp"]).mean()
            )
        detail.extend(logs)
        result["arms"][arm] = dict(
            **{k: sum(int(r[k]) for r in logs) for k in ("replace", "correct", "wrong", "missed")},
            abstain=sum(r.get("action") == "ABSTAIN" for r in logs),
            invalid=sum(r.get("api", "valid") != "valid" for r in logs),
            metrics=summary(x),
        )
        print(
            arm,
            result["arms"][arm]["replace"],
            result["arms"][arm]["wrong"],
            float(x.net_bp.mean()),
            float(x.net_bp.sum()),
            flush=True,
        )
    for arm, x in paths.items():
        result["arms"][arm]["vs"] = {name: paired(y, x) for name, y in paths.items() if name != arm}
    pd.DataFrame(detail).to_csv(OUT / (stage + "_picks.csv"), index=False)
    pd.concat(paths, names=["arm", "signal"]).to_csv(OUT / (stage + "_daily.csv"))
    seal(OUT / (stage + ".json"), result)
    print("done", stage, digest(result))
