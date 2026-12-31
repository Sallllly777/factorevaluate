"""Daily target replay on sealed decisions, including parent/child shadow portfolios."""

import json
from collections import defaultdict

import numpy as np
import pandas as pd
from evaluate54 import design
from evolve53 import Prefix, material
from expand52 import simulate
from fe_memory.audit import paired, summary
from fe_memory.base import check, digest, read, seal
from fourth.portfolio import Panel
from live54 import receipts
from parents54 import OLD, OUT, ROOT
from selection53 import pick, slate, source
from weights54 import blend, weights

from factor_evolution.library.study import panel_hash


def report(sample):
    exp, packets = design()
    rec = read(ROOT / "selection.json")
    log = rec["log"]
    api, cost = receipts()
    check(rec["cost"] == cost and rec["selections"] == digest(log))
    folds, _ = source()
    base = read(OLD / "base.json")
    data, src, cal = sample
    stop = max(f["stop"] for f in folds.values())
    p = Panel(data, stop)
    market = Prefix(data, stop)
    paths = defaultdict(list)
    decisions = []
    edits = []
    traces = []
    cache = {}

    def target(f, node):
        cut, start, end = cal[f["fold"]]
        key = (f["fold"], node["plan_id"] if node else None)
        if key not in cache:
            cache[key] = p.execute(node, cut, start, "dynamic", 0)[0].iloc[start:end].copy()
        return cache[key].iloc[f["first"] - start : f["stop"] - start]

    for t, f in folds.items():
        a, b = f["first"], f["stop"]
        original = target(f, None)
        paths["B0"].append(original)
        ref = simulate(data, p, original, a, b)
        rows = read(OLD / "audit" / (t + ".json"))
        byid = {r["id"]: r for r in rows}
        rank = exp["ranks"][t]
        for key in ("old", "new"):
            paths["Seed_" + key].append(target(f, exp["seeds"][rank[key]]))
        choices = {k: base[t][k]["choice"] for k in ("PoolKeep", "R1", "R2a")}
        children = {}
        for arm, r in log[t].items():
            if arm != "Rule":
                check(r["action"] == api[t + "." + arm]["decision"].get("id"))
            top = slate(rows + ([r] if r["novel"] else []))
            check(r["slate"] == [x["id"] for x in top] and pick(top) == r["choice"])
            choices[arm] = r["choice"]
            s = exp["seeds"][r["seat"]]
            parent = target(f, s)
            forced = parent
            valid = r["status"] in ("accepted", "gates")
            selected = r["novel"] and r["id"] == r["choice"]
            item = dict(
                period=t,
                arm=arm,
                seed=r["seat"],
                strong=rank["stats"][r["seat"]]["strong"],
                action=r["action"],
                plan=r["id"],
                edit=json.dumps(r.get("edit")),
                status=r["status"],
                reasons="|".join(r.get("reasons", [])),
                novel=r["novel"],
                short=r["novel"] and r["id"] in r["slate"],
                deployed=selected,
                train=r.get("anchor_gain"),
                veto="|".join(r.get("audit", {}).get("veto", [])),
            )
            if valid:
                node = r["node"]
                if r["id"] not in children:
                    y = material(market, data, node, b)
                    check(panel_hash(y.iloc[: f["search"]]) == r["signal"])
                    if r["accepted"]:
                        check(panel_hash(y.iloc[: f["cut"]]) == r["review_hash"])
                    check(node["id"] not in data["ids"].values())
                    p.scores[node["id"]] = y.reindex(p.mask.index)
                    p.targets.pop(node["plan_id"], None)
                    cut, start, _ = cal[f["fold"]]
                    orders = p.execute(node, cut, start, "dynamic", 0)[0].iloc[a:b].copy()
                    children[r["id"]] = orders, simulate(data, p, orders, a, b)
                    p.scores.pop(node["id"])
                    p.targets.pop(node["plan_id"], None)
                forced, real = children[r["id"]]
                parentnet = simulate(data, p, parent, a, b).net_bp
                item.update(
                    vs_parent=float((real.net_bp - parentnet).sum()),
                    vs_base=float((real.net_bp - ref.net_bp).sum()),
                )
                if r["novel"]:
                    byid[r["id"]] = r
            paths["Shadow_" + arm].append(forced)
            edits.append(item)

        used = {}
        for arm, k in choices.items():
            if k and k not in used:
                r = byid[k]
                if k in children:
                    full, daily = children[k]
                else:
                    full = target(f, r["node"])
                    daily = simulate(data, p, full, a, b)
                diff = daily.net_bp - ref.net_bp
                trace = weights(diff, r["audit"]["series"])
                for i, w in enumerate(trace):
                    if w["settled"]:
                        check(daily.valuation.iloc[w["settled"] - 1] <= daily.index[i])
                used[k] = (full, trace)
            full, trace = used[k] if k else (original, [])
            w = [z["weight"] for z in trace]
            for date, z in zip(full.index, trace, strict=bool(k)):
                traces.append(dict(arm=arm, period=t, date=str(date.date()), **z))
            for suffix, orders, mean in (
                ("", full, float(bool(k))),
                ("_25", blend(original, full, 0.25) if k else original, 0.25 if k else 0.0),
                ("_Dyn", blend(original, full, w) if k else original, float(np.mean(w)) if k else 0.0),
            ):
                name = arm + suffix
                paths[name].append(orders)
                decisions.append(
                    dict(period=t, arm=name, plan=k, seed=byid[k]["seat"] if k else "KEEP", weight=mean)
                )
        print("Replay", t, flush=True)

    old = pd.read_csv("reports/llm_v1/study53/report_daily.csv")
    series = {}
    same = {}
    curves = {}
    for arm, blocks in paths.items():
        orders = pd.concat(blocks)
        check(len(orders) == 479 and orders.index.is_unique)
        h = panel_hash(orders)
        if h not in curves:
            curves[h] = pd.concat(
                [
                    simulate(data, p, orders.loc[p.mask.index[a:b]], a, b, True).assign(fold=g)
                    for g, (_, a, b) in cal.items()
                ]
            )
        else:
            same[arm] = next(k for k, v in series.items() if v is curves[h])
        x = series[arm] = curves[h]
        if arm in ("B0", "R1", "R2a", "PoolKeep"):
            prev = old.loc[old.arm == arm]
            check(list(prev.signal) == list(x.index.strftime("%Y-%m-%d")))
            for c in ("gross_bp", "traded", "net_bp", "after_public_bp"):
                check(np.allclose(x[c], prev[c], atol=1e-9, rtol=0))
        print(arm, round(x.net_bp.sum(), 3), same.get(arm, ""), flush=True)

    for d in decisions:
        f = folds[d["period"]]
        idx = p.mask.index[f["first"] : f["stop"]]
        d["diff_bp"] = float(
            (series[d["arm"]].loc[idx, "net_bp"] - series["B0"].loc[idx, "net_bp"]).sum()
        )
    results = {}
    for arm, x in series.items():
        m = summary(x)
        m["stress_total_bp"] = float(x.stress_net_bp.sum())
        m["public_total_bp"] = float(x.after_public_bp.sum())
        cand = [d for d in decisions if d["arm"] == arm and d["plan"]]
        m["replaced"] = len(cand)
        m["losses"] = sum(d["diff_bp"] < -1e-8 for d in cand)
        m["loss_bp"] = sum(min(0, d["diff_bp"]) for d in cand)
        m["gain_bp"] = sum(max(0, d["diff_bp"]) for d in cand)
        m["carry_bp"] = (
            m["cumulative_bp"] - float(series["B0"].net_bp.sum()) - m["loss_bp"] - m["gain_bp"]
        )
        m["fold_bp"] = {k: float(v.net_bp.sum()) for k, v in x.groupby("fold")}
        m["same"] = same.get(arm)
        results[arm] = m
    pairs = {}
    for left, right in (
        [
            ("Seed_old", "Seed_new"),
            ("Seed_old", "Shadow_Old"),
            ("Seed_new", "Shadow_New"),
            ("Shadow_Rule", "Shadow_Fix"),
            ("Shadow_Old", "Shadow_New"),
            ("Shadow_New", "Shadow_Fix"),
            ("PoolKeep", "Fix"),
            ("PoolKeep_Dyn", "Fix_Dyn"),
            ("Rule_Dyn", "Fix_Dyn"),
            ("New_Dyn", "Fix_Dyn"),
        ]
        + [(a, b) for a in ("PoolKeep", "R1", "R2a", "Fix") for b in (a + "_Dyn", a + "_25")]
        + [(a + "_25", a + "_Dyn") for a in ("PoolKeep", "R1", "R2a", "Fix")]
        + [("B0", b) for b in series if b != "B0"]
    ):
        pairs[left + "->" + right] = paired(series[left], series[right])
    OUT.mkdir(exist_ok=True, parents=True)
    for k, rows in [
        ("edits", edits),
        ("decisions", decisions),
        ("weights", traces),
        (
            "parents",
            [
                dict(period=t, alias=k, old=k == r["old"], new=k == r["new"], **x)
                for t, r in exp["ranks"].items()
                for k, x in r["stats"].items()
            ],
        ),
    ]:
        pd.DataFrame(rows).to_csv(OUT / (k + ".csv"), index=False)
    pd.concat(series, names=["arm", "signal"]).to_csv(OUT / "daily.csv")
    seal(
        OUT / "report.json",
        dict(metrics=results, paired=pairs, api=cost, selection=digest(log), jobs=rec["jobs"]),
    )
