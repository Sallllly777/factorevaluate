"""5C.3c: compare continuous accounts, independent 11-case trials, and B0 risk overlays."""

from collections import defaultdict

import numpy as np
import pandas as pd
from control55 import CONFIG, OUT, ROOT, risk_path
from expand52 import simulate
from fe_memory.audit import paired, summary
from fe_memory.base import check, digest, read, seal
from parents54 import OUT as LAST
from selection53 import ROOT as PREVIOUS
from selection53 import source
from weights54 import blend, weights

from factor_evolution.library.study import panel_hash
from factor_evolution.search.contracts import START


def report(sample, p, folds, exp, nodes, allocation, log, accounts):
    data, src, cal = sample
    check(read(ROOT / "selection.json") == log)
    _, pool = source()
    old = read(PREVIOUS / "base.json")
    # Always-on unscaled baseline reference; settlement lag is measured on the market calendar.
    unscaled = accounts["B0"]
    trace = risk_path(unscaled.net_bp)
    trace["last_valuation"] = unscaled.valuation.shift(2)
    check((trace.last_valuation.iloc[2:] == trace.index[2:]).all())
    paths = defaultdict(list)
    cases = []
    deploy = []
    cache = {}

    def target(f, node):
        cut, start, end = cal[f["fold"]]
        key = f["fold"], node["plan_id"] if node else None
        if key not in cache:
            cache[key] = p.execute(node, cut, start, "dynamic", 0)[0].iloc[start:end].copy()
        return cache[key].iloc[f["first"] - start : f["stop"] - start]

    for t, f in folds.items():
        a, b = f["first"], f["stop"]
        rec = log[t]
        base = target(f, None)
        block = trace.loc[base.index]
        check(block.sigma.notna().all())
        paths["B0"].append(base)
        paths["Static75"].append(base * 0.75)
        for k in ("Risk", "DD", "Vol"):
            paths[k].append(base.mul(block[k], axis=0))
        outer = cal[f["fold"]][0]
        hist = trace.Risk.iloc[121 : outer - START]
        check(len(hist) > 0 and hist.index[-1] < base.index[0])
        paths["StaticTrain"].append(base * float(hist.mean()))
        aa = allocation[t]
        for arm, alias in (
            ("Previous", aa["previous"]),
            ("StrongOnly", aa["previous"] if aa["previous"] in aa["eligible"] else None),
            ("Diverse", aa["selected"]),
        ):
            paths[arm].append(target(f, exp["seeds"][alias]) if alias else base)
        byname = {k: target(f, n) for k, n in nodes.items()}
        for k, x in byname.items():
            paths[k].append(x)
        for gen, k in rec["winners"].items():
            paths[gen + "Pick"].append(byname[k])
        # Deployed only after review. The full case study bypasses parent allocation for attribution.
        ref = simulate(data, p, base, a, b)
        trial = {}
        for name, key in (("Case", "challenger"), ("Deploy", "deployed")):
            cand = rec[key]
            if cand and cand not in trial:
                diff = simulate(data, p, byname[cand], a, b).net_bp - ref.net_bp
                w = weights(diff, rec["records"][cand]["audit"]["series"])
                trial[cand] = blend(base, byname[cand], [d["weight"] for d in w])
            selected = trial[cand] if cand else base
            paths[name].append(selected)
            paths[name + "Risk"].append(selected.mul(block.Risk, axis=0))
        # Rebuild the prior best rule from pre-decision state, without importing historical returns.
        r2 = old[t]["R2a"]["choice"]
        r2target = base
        if r2:
            item = next(r for r in read(PREVIOUS / "audit" / (t + ".json")) if r["id"] == r2)
            check(item["node"] == next(r["node"] for r in pool[t] if r["id"] == r2))
            full = target(f, item["node"])
            w = weights(simulate(data, p, full, a, b).net_bp - ref.net_bp, item["audit"]["series"])
            r2target = blend(base, full, [d["weight"] for d in w])
        paths["R2a_Dyn"].append(r2target)
        paths["R2aRisk"].append(r2target.mul(block.Risk, axis=0))
        deploy.append(
            dict(
                period=t,
                case=rec["case"],
                parent=aa["selected"],
                reason=aa["reason"],
                g2=rec["winners"]["G2"],
                g3=rec["winners"]["G3"],
                challenger=rec["challenger"],
                deployed=rec["deployed"],
                risk=float(block.Risk.mean()),
            )
        )
        isolated = {"B0": ref}
        for k, x in byname.items():
            isolated[k] = simulate(data, p, x, a, b)
        for k, r in rec["records"].items():
            x = isolated[k]
            before = isolated[r["parent"]]
            cases.append(
                dict(
                    period=t,
                    case=rec["case"],
                    arm=k,
                    parent=r["parent"],
                    train_gain=r["anchor_gain"],
                    train_seed=r["vs_seed"],
                    train_immediate=r["parent_gain"],
                    vol_delta=r["vol_delta"],
                    amount_delta=r["amount_delta"],
                    train_traded=r["traded"],
                    passed=r["accepted"],
                    reasons="|".join(r["reasons"]),
                    risk_ok=not r["risk"],
                    veto="|".join(r.get("audit", {}).get("veto", [])),
                    reviewed="audit" in r,
                    vs_base=float((x.net_bp - ref.net_bp).sum()),
                    vs_seed=float((x.net_bp - isolated["G0"].net_bp).sum()),
                    vs_parent=float((x.net_bp - before.net_bp).sum()),
                    traded=float(x.traded.mean()),
                    test_vol=float((x.vol20_abs - ref.vol20_abs).mean()),
                    test_amount=float((x.log_amount20_abs - ref.log_amount20_abs).mean()),
                )
            )
        print("Valued", t, flush=True)

    old_daily = pd.read_csv(LAST / "daily.csv")
    curves = {}
    series = {}
    stats = {}
    for name, parts in paths.items():
        orders = pd.concat(parts)
        check(orders.index.is_unique and len(orders) == 479)
        h = panel_hash(orders)
        if h not in curves:
            curves[h] = pd.concat(
                [
                    simulate(data, p, orders.loc[p.mask.index[a:b]], a, b, True).assign(fold=g)
                    for g, (_, a, b) in cal.items()
                ]
            )
        x = series[name] = curves[h]
        if name in ("B0", "R2a_Dyn", "Previous"):
            prev = old_daily[old_daily.arm == ("Seed_new" if name == "Previous" else name)]
            check(list(prev.signal) == list(x.index.strftime("%Y-%m-%d")))
            for c in ("gross_bp", "traded", "net_bp", "after_public_bp"):
                check(np.allclose(x[c], prev[c], rtol=0, atol=1e-9), name + " drift")
        stats[name] = dict(
            **summary(x),
            public_total=float(x.after_public_bp.sum()),
            stress_total=float(x.stress_net_bp.sum()),
            order_hash=h,
            folds={g: float(y.net_bp.sum()) for g, y in x.groupby("fold")},
        )
        print(name, round(x.net_bp.sum(), 3), flush=True)
    pairs = {}
    groups = [("B0", k) for k in series if k != "B0"] + [
        ("Risk", "DeployRisk"),
        ("StaticTrain", "Risk"),
        ("Static75", "Risk"),
        ("R2a_Dyn", "R2aRisk"),
        ("Previous", "Diverse"),
        ("StrongOnly", "Diverse"),
        ("G0", "G1"),
    ]
    for name, node in nodes.items():
        if node["depth"] > 1:
            groups.extend(
                [(log[next(iter(log))]["records"][name]["parent"], name), ("G0", name), ("G1", name)]
            )
    for left, right in dict.fromkeys(groups):
        pairs[left + "->" + right] = paired(series[left], series[right])
    OUT.mkdir(parents=True, exist_ok=True)
    cases = pd.DataFrame(cases)
    cases.to_csv(OUT / "cases.csv", index=False)
    pd.DataFrame(deploy).to_csv(OUT / "decisions.csv", index=False)
    pd.concat(series, names=["arm", "signal"]).to_csv(OUT / "daily.csv")
    trace.loc[series["B0"].index].to_csv(OUT / "risk.csv", index_label="signal")
    groups = {}
    for sample_name, rows in (("original11", cases[cases.case]), ("all24", cases)):
        groups[sample_name] = {}
        for name, z in rows.groupby("arm"):
            groups[sample_name][name] = dict(
                n=len(z),
                risk_ok=int(z.risk_ok.sum()),
                train_ok=int(z.passed.sum()),
                reviewed=int(z.reviewed.sum()),
                beat_base=int((z.vs_base > 0).sum()),
                beat_seed=int((z.vs_seed > 0).sum()),
                vs_base=float(z.vs_base.sum()),
                vs_seed=float(z.vs_seed.sum()),
                vs_parent=float(z.vs_parent.sum()),
                means={
                    k: float(z[k].mean())
                    for k in (
                        "train_gain",
                        "train_seed",
                        "vol_delta",
                        "amount_delta",
                        "train_traded",
                        "traded",
                        "test_vol",
                        "test_amount",
                    )
                },
            )
    seal(
        OUT / "report.json",
        dict(
            selection=digest(log),
            config=CONFIG,
            groups=groups,
            metrics=stats,
            paired=pairs,
            requests=0,
            source=digest(read(ROOT / "lineage.json")),
        ),
    )
