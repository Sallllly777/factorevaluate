"""Rebuild 5C.3c benchmark orders and deploy frozen elites without resetting holdings monthly."""

from collections import defaultdict

import numpy as np
import pandas as pd
from bank56 import OUT, PLAN, ROOT
from control55 import OUT as PREV
from expand52 import simulate
from fe_memory.audit import paired, summary
from fe_memory.base import check, digest, read, seal
from weights54 import blend, weights

from factor_evolution.library.study import panel_hash
from factor_evolution.search.contracts import START


def report(sample, bank, folds, records, plans):
    data, src, cal = sample
    p = bank.p
    selection = read(ROOT / "selection.json")
    check(selection["digest"] == digest(plans))
    bank.signature.clear()
    # Restore the reference used in round 3: unbuffered, unscaled B0 with fully settled labels.
    daily = simulate(data, p, p.target(None), START, p.stop)
    recent = daily.net_bp.shift(2).rolling(60).mean()
    trend = (0.5 + 0.5 * recent.gt(0).astype(float)).rolling(5).mean()
    paths = defaultdict(list)
    actions = []
    decisions = []
    traces = []
    cache = {}

    def target(k, f, band=0.05):
        cut, start, end = cal[f["fold"]]
        key = f["fold"], k, band
        if key not in cache:
            node = bank.nodes[k]
            cache[key] = p.execute(node, cut, start, "dynamic", band)[0].iloc[start:end].copy()
            if node:
                p.targets.pop(node["plan_id"], None)
        return cache[key].iloc[f["first"] - start : f["stop"] - start]

    for t, f in folds.items():
        a, b = f["first"], f["stop"]
        base = target("B0", f)
        multiplier = trend.loc[base.index]
        check(
            multiplier.notna().all() and (daily.valuation.shift(2).loc[base.index] <= base.index).all()
        )
        paths["B0"].append(target("B0", f, 0))
        paths["Buffer"].append(base)
        paths["BufferTrend"].append(base.mul(multiplier, axis=0))
        paths["Parent"].append(target(records[t]["seed"], f))
        paths["First"].append(target(records[t]["first"], f))
        isolated = {}

        def account(k, f=f, a=a, b=b, isolated=isolated):
            if k not in isolated:
                isolated[k] = simulate(data, p, target(k, f), a, b).net_bp
            return isolated[k]

        ref = account("B0")
        for arm, r in plans[t].items():
            k = r["best"]
            if k:
                w = weights(account(k) - ref, r["stats"][k]["audit"]["series"])
                for stamp, z in zip(base.index, w, strict=True):
                    if z["settled"]:
                        check(data["mask"].index[a + z["settled"] + 1] <= stamp)
                    traces.append(dict(period=t, arm=arm, signal=stamp, **z))
                o = blend(base, target(k, f), [x["weight"] for x in w])
            else:
                o = base
            paths[arm].append(o)
            paths[arm + "_Trend"].append(o.mul(multiplier, axis=0))
            paths["Shadow_" + arm].append(target(r["shadow"], f))
            paths["Terminal_" + arm].append(target(list(r["stats"])[-1], f))
            paths["Second_" + arm].append(
                target(next((c for c in r["stats"] if c.count("/") == 2), records[t]["first"]), f)
            )
            decisions.append(
                dict(
                    period=t,
                    arm=arm,
                    seed=r["seed"],
                    defect=records[t]["diagnosis"],
                    second=r["armslot"],
                    trial=r["attempted"],
                    elite=len(r["elite"]),
                    deploy=k,
                    champion=r["shadow"],
                    rollback=k is not None and k != list(r["stats"])[-1],
                    memory=len(r["third_memory"]),
                )
            )
            for key, s in r["stats"].items():
                parent, op = key.rsplit("/", 1)
                actions.append(
                    dict(
                        period=t,
                        arm=arm,
                        plan=key,
                        parent=parent,
                        op=op,
                        gen=key.count("/"),
                        edge=s["edge"],
                        recent=s["recent"],
                        risk=s["risk"],
                        turn=s["turn"],
                        admitted=s["admitted"],
                        reject="|".join(s["reject"]),
                        elite=key in r["elite"],
                        veto="|".join(s.get("audit", {}).get("veto", [])),
                        deployed=key == k,
                        delta_parent=float((account(key) - account(parent)).sum()),
                        delta_buffer=float((account(key) - ref).sum()),
                    )
                )
        print("Test", t, flush=True)

    curve = {}
    series = {}
    totals = {}
    old = pd.read_csv(PREV / "supplement_daily.csv")
    for k, parts in paths.items():
        orders = pd.concat(parts)
        check(len(orders) == 479 and orders.index.is_unique)
        uid = panel_hash(orders)
        if uid not in curve:
            curve[uid] = pd.concat(
                [
                    simulate(data, p, orders.loc[p.mask.index[a:b]], a, b, True).assign(fold=g)
                    for g, (_, a, b) in cal.items()
                ]
            )
        x = series[k] = curve[uid]
        if k in ("B0", "Buffer", "BufferTrend"):
            orig = old[old.arm == k]
            check(list(orig.signal) == list(x.index.strftime("%Y-%m-%d")))
            for col in ("net_bp", "gross_bp", "traded", "after_public_bp", "stress_net_bp"):
                check(np.allclose(x[col], orig[col], atol=1e-9, rtol=0), k + " drift")
        totals[k] = dict(
            **summary(x),
            order_hash=uid,
            public_total=float(x.after_public_bp.sum()),
            stress_total=float(x.stress_net_bp.sum()),
            fold_bp={g: float(v.net_bp.sum()) for g, v in x.groupby("fold")},
        )
        print(k, round(x.net_bp.sum(), 3), flush=True)
    for r in decisions:
        f = folds[r["period"]]
        dates = p.mask.index[f["first"] : f["stop"]]
        for suffix, ref, col in [("", "Buffer", "delta"), ("_Trend", "BufferTrend", "trend_delta")]:
            r[col] = float(
                (
                    series[r["arm"] + suffix].loc[dates, "net_bp"] - series[ref].loc[dates, "net_bp"]
                ).sum()
            )
    pairs = {}
    for a, b in (
        [("Buffer", k) for k in series if k != "Buffer"]
        + [("BufferTrend", k) for k in series if k != "BufferTrend"]
        + [
            (pref + a + suff, pref + b + suff)
            for pref, suff in (("", ""), ("", "_Trend"), ("Shadow_", ""), ("Second_", ""))
            for a, b in (("R", "L"), ("R", "RM"), ("RM", "LM"), ("L", "LM"), ("R", "LM"))
        ]
    ):
        pairs[a + "->" + b] = paired(series[a], series[b])
    for arm in PLAN["arms"]:
        pairs["Terminal_" + arm + "->Shadow_" + arm] = paired(
            series["Terminal_" + arm], series["Shadow_" + arm]
        )
    stats = {}
    for arm in PLAN["arms"]:
        rows = [x for x in actions if x["arm"] == arm]
        dec = [x for x in decisions if x["arm"] == arm]
        total = sum(d["trial"] for d in dec)

        def count(rr):
            return dict(
                trials=len(rr),
                unique=len({r["plan"] for r in rr}),
                admitted=sum(r["admitted"] for r in rr),
                elite=sum(r["elite"] for r in rr),
                used=sum(r["deployed"] for r in rr),
                win_parent=sum(r["delta_parent"] > 1e-9 for r in rr),
                win_buffer=sum(r["delta_buffer"] > 1e-9 for r in rr),
                qualified_win=sum(r["admitted"] and r["delta_buffer"] > 1e-9 for r in rr),
            )

        stats[arm] = dict(
            **count(rows),
            attempts=total,
            deploy_win=sum(bool(d["deploy"]) and d["delta"] > 1e-9 for d in dec),
            rollback=sum(d["rollback"] for d in dec),
            early_exit=sum(d["trial"] < 3 for d in dec),
            generations={str(i): count([x for x in rows if x["gen"] == i]) for i in (1, 2, 3)},
        )
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(series, names=["arm", "signal"]).to_csv(OUT / "daily.csv")
    pd.DataFrame(decisions).to_csv(OUT / "decisions.csv", index=False)
    pd.DataFrame(actions).to_csv(OUT / "actions.csv", index=False)
    pd.DataFrame(
        traces, columns=["period", "arm", "signal", "weight", "settled", "net_seen", "z", "sigma"]
    ).to_csv(OUT / "exposure.csv", index=False)
    seal(
        OUT / "report.json",
        dict(
            selection=selection["digest"],
            metrics=totals,
            efficiency=stats,
            paired=pairs,
            api=selection["api"],
            batch=selection["batch"],
        ),
    )
