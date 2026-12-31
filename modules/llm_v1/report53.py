"""Realized results opened only after offline choices. Shadow = forced deployment, never a live policy."""

import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from evolve53 import Prefix, frozen, material
from expand52 import simulate
from fe_memory.audit import paired, summary
from fe_memory.base import check, digest, inputs, read, seal
from fourth.portfolio import Panel
from selection53 import OLD, OUT, ROOT, pick, policies, slate, source

from factor_evolution.library.study import panel_hash


def run(stage="report", sample=None):
    full = stage == "report"
    exp, _ = frozen()
    folds, pool = source()
    base = read(ROOT / "base.json")
    logs = {}
    fees = None
    if full:
        for group in ["rules", "model"]:
            res = read(ROOT / (group + ".json"))
            check(res["parents"] == digest(exp))
            if group == "model":
                fees = res["cost"]
            for t, x in res["log"].items():
                logs.setdefault(t, {}).update(x)
    sealed = {}
    for t, f in folds.items():
        rows = read(ROOT / "audit" / (t + ".json"))
        check(policies(f, rows) == base[t])
        sealed[t] = dict(base[t])
        for arm, r in logs.get(t, {}).items():
            ranked = slate(rows + ([r] if r["accepted"] else []))
            check(r["slate"] == [z["id"] for z in ranked] and pick(ranked) == r["choice"])
            sealed[t][arm] = dict(slate=r["slate"], choice=r["choice"])
    seal(ROOT / (stage + "-picks.json"), sealed)
    data, src, cal = sample or inputs()
    stop = max(b for _, _, b in cal.values())
    p = Panel(data, stop)
    market = Prefix(data, stop) if full else None
    cache = {}

    def unit(f, item):
        a, b = f["first"], f["stop"]
        k = f["fold"], item["plan_id"] if item else None
        cut, first, last = cal[f["fold"]]
        if k not in cache:
            target = p.execute(item, cut, first, "dynamic", 0)[0]
            cache[k] = target.iloc[first:last].copy()
        return cache[k].iloc[a - first : b - first]

    def isolated(f, target):
        return simulate(data, p, target, f["first"], f["stop"]).net_bp

    prior52 = read(OLD / "labels.json")
    labels = {(x["t"], x["plan"]): x["delta"] for x in prior52}
    check(len(labels) == 238)
    paths = defaultdict(list)
    details = []
    edits = []
    audit = []
    for t, f in folds.items():
        nodes = {r["id"]: r["node"] for r in pool[t]}
        for r in read(ROOT / "audit" / (t + ".json")):
            m = r["audit"]
            audit.append(
                dict(
                    period=t,
                    seat=r["seat"],
                    family=r["node"]["family"],
                    plan=r["id"],
                    train=r["anchor_gain"],
                    median=m["median"],
                    edge=m["edge"],
                    se=m["se"],
                    veto="|".join(m["veto"]),
                    old=r["id"] in base[t]["R1"]["slate"],
                    new=r["id"] in base[t]["PoolKeep"]["slate"],
                    gain=labels[t, r["id"]],
                )
            )
        if full:
            seed = exp["parents"][t]["seed"]
            parent_target = unit(f, seed)
            paths["Parent"].append(parent_target)
            parent_net = isolated(f, parent_target)
            ref = isolated(f, unit(f, None))
            for arm, r in logs[t].items():
                valid = r["status"] in ("accepted", "gates")
                forced = parent_target
                item = dict(
                    period=t,
                    arm=arm,
                    parent=seed["alias"],
                    plan=r["id"],
                    edit=json.dumps(r["edit"], separators=(",", ":")),
                    status=r["status"],
                    train=r.get("anchor_gain"),
                    reasons="|".join(r.get("reasons", [])),
                    admitted=r["accepted"],
                    short=r["accepted"] and r["id"] in r["slate"],
                    used=r["accepted"] and r["choice"] == r["id"],
                )
                if valid:
                    n = r["node"]
                    y = material(market, data, n, f["stop"])
                    check(
                        panel_hash(y.iloc[: f["search"]]) == r["signal"],
                        "Rebuilt training score changed",
                    )
                    if r["accepted"]:
                        check(panel_hash(y.iloc[: f["cut"]]) == r["review_hash"])
                    check(n["id"] not in data["ids"].values())
                    p.scores[n["id"]] = y.reindex(p.mask.index)
                    p.targets.pop(n["plan_id"], None)
                    cut, a, b = cal[f["fold"]]
                    forced = p.execute(n, cut, a, "dynamic", 0)[0].iloc[f["first"] : f["stop"]].copy()
                    net = isolated(f, forced)
                    item.update(
                        vs_parent=float((net - parent_net).mean()),
                        vs_anchor=float((net - ref).mean()),
                        tree=json.dumps(n["tree"], separators=(",", ":")),
                    )
                    if r["accepted"]:
                        labels[t, r["id"]] = item["vs_anchor"]
                        nodes[r["id"]] = n
                    p.scores.pop(n["id"])
                    p.targets.pop(n["plan_id"], None)
                paths["Shadow_" + arm].append(forced)
                edits.append(item)
                if item["used"]:
                    item["target"] = True
        for arm, d in sealed[t].items():
            k = d["choice"]
            check(len(set(d["slate"])) == 3 and (not k or k in d["slate"]))
            selected = nodes[k] if k else None
            if selected and "history" in selected:
                check(logs[t][arm]["id"] == k)
                orders = paths["Shadow_" + arm][-1]
            else:
                orders = unit(f, selected)
            paths[arm].append(orders)
            wins = sum(labels[t, s] > 1e-10 for s in d["slate"])
            diff = labels[t, k] if k else 0.0
            details.append(
                dict(
                    period=t,
                    arm=arm,
                    plan=k,
                    seat=selected["alias"] if k else "KEEP",
                    positive=wins,
                    opportunity=wins > 0,
                    replace=bool(k),
                    good=diff > 1e-10,
                    bad=diff < -1e-10,
                    missed=not k and wins > 0,
                    delta=diff,
                )
            )
        print("post-seal", t, flush=True)
    old = pd.read_csv("reports/llm_v1/study52/score_daily.csv")
    series = {}
    allstats = {}
    for arm, parts in paths.items():
        orders = pd.concat(parts)
        check(orders.index.is_unique and len(orders) == 479)
        segments = []
        for fold, (_, a, b) in cal.items():
            idx = p.mask.index[a:b]
            seg = simulate(data, p, orders.loc[idx], a, b, True).assign(fold=fold)
            segments.append(seg)
        x = series[arm] = pd.concat(segments)
        if arm in ("B0", "R1", "R2a", "R2b"):
            original = old.loc[old.arm == arm]
            check(list(original.signal) == list(x.index.strftime("%Y-%m-%d")))
            for k in ("net_bp", "gross_bp", "traded", "after_public_bp"):
                check(np.allclose(x[k], original[k], atol=1e-9, rtol=0))
        rows = [r for r in details if r["arm"] == arm]
        counts = {
            k: sum(int(r[k]) for r in rows)
            for k in ("replace", "good", "bad", "missed", "positive", "opportunity")
        }
        allstats[arm] = dict(**counts, metrics=summary(x))
        print(
            arm,
            counts["positive"],
            counts["opportunity"],
            counts["bad"],
            round(float(x.net_bp.sum()), 3),
            flush=True,
        )
    for arm, x in series.items():
        refs = (
            ["Parent", "Shadow_G0", "Shadow_G1", "Shadow_L2"]
            if arm.startswith("Shadow")
            else ["B0", "R1", "PoolKeep", "L2", "G0", "G1"]
        )
        allstats[arm]["vs"] = {k: paired(series[k], x) for k in refs if k in series and k != arm}
    for r in details:
        f = folds[r["period"]]
        dates = p.mask.index[f["first"] : f["stop"]]
        r["actual_diff_bp"] = float(
            (series[r["arm"]].loc[dates, "net_bp"] - series["B0"].loc[dates, "net_bp"]).sum()
        )
    gen = {}
    if full:
        for arm in ("G0", "G1", "L2", "L2M"):
            rows = [r for r in edits if r["arm"] == arm]
            check(len(rows) == 24)
            gen[arm] = dict(
                status=dict(Counter(r["status"] for r in rows)),
                unique=len({r["plan"] for r in rows if "vs_parent" in r}),
                wins=sum(r.get("vs_parent", 0) > 1e-10 for r in rows),
                losses=sum(r.get("vs_parent", 0) < -1e-10 for r in rows),
                **{k: sum(int(r[k]) for r in rows) for k in ("admitted", "short", "used")},
            )
    out = dict(arms=allstats, edits=gen, fees=fees, choices=digest(sealed), snapshot=src["snapshot"])
    OUT.mkdir(parents=True, exist_ok=True)
    seal(OUT / (stage + ".json"), out)
    pd.DataFrame(details).to_csv(OUT / (stage + "_choices.csv"), index=False)
    pd.DataFrame(audit).to_csv(OUT / "audit.csv", index=False)
    if edits:
        pd.DataFrame(edits).to_csv(OUT / "edits.csv", index=False)
    pd.concat(series, names=["arm", "signal"]).to_csv(OUT / (stage + "_daily.csv"))
    print(gen, digest(out))
