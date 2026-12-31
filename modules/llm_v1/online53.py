"""Exploratory expanding historical ledger; never a new independent holdout."""

import pandas as pd
from expand52 import simulate
from fe_memory.audit import paired, summary
from fe_memory.base import check, read, seal
from fourth.portfolio import Panel
from selection53 import OLD, OUT, ROOT, source


def select(rows, history):
    # One vote per completed interval for each exact plan. Beta(1,1) shrinkage.
    ranked = []
    for r in rows:
        v = [x["delta"] for x in history if x["plan"] == r["id"]]
        n = len(v)
        wins = sum(x > 1e-10 for x in v)
        rate = (1 + wins) / (2 + n)
        center = sum(max(-10, min(10, x)) for x in v) / (n + 2)
        ranked.append(
            dict(
                id=r["id"],
                seat=r["seat"],
                n=n,
                wins=wins,
                rate=rate,
                center=center,
                train=r["anchor_gain"],
            )
        )
    ranked.sort(key=lambda x: (-x["rate"], -x["center"], -x["train"], x["id"]))
    shortlist = []
    for r in ranked:
        if not any(x["seat"] == r["seat"] for x in shortlist):
            shortlist.append(r)
        if len(shortlist) == 3:
            break
    check(len(shortlist) == 3)
    good = [r for r in shortlist if r["n"] >= 3 and r["rate"] > 0.5 and r["center"] > 0]
    return shortlist, good[0]["id"] if good else None


def supplemental(sample):
    data, src, cal = sample
    folds, pool = source()
    ledger = read(OLD / "labels.json")
    idx = data["mask"].index
    plans = {}
    for t, f in folds.items():
        first = str(idx[f["first"]].date())
        hist = [x for x in ledger if x["last_valuation"] < first]
        check(all(folds[x["t"]]["stop"] + 1 < f["first"] for x in hist))
        s, k = select(pool[t], hist)
        plans[t] = dict(
            slate=s,
            choice=k,
            asof=first,
            max_valuation=max([x["last_valuation"] for x in hist], default=None),
        )
    seal(ROOT / "online-picks.json", plans)
    p = Panel(data, max(x[2] for x in cal.values()))
    labels = {(x["t"], x["plan"]): x["delta"] for x in ledger}
    keys = {}
    daily = {}
    out = {}
    detail = []
    for arm in ["B0", "Online", "OnlineKeep"]:
        parts = []
        dec = []
        for t, f in folds.items():
            ps = plans[t]
            s = ps["slate"]
            k = None if arm == "B0" else ps["choice"] if arm == "OnlineKeep" else s[0]["id"]
            node = next((r["node"] for r in pool[t] if r["id"] == k), None)
            check(k is None or node is not None)
            cut, a, b = cal[f["fold"]]
            z = (f["fold"], k)
            if z not in keys:
                keys[z] = p.execute(node, cut, a, "dynamic", 0)[0].iloc[a:b]
            parts.append(keys[z].iloc[f["first"] - a : f["stop"] - a])
            n = sum(labels[t, r["id"]] > 1e-10 for r in s)
            delta = labels[t, k] if k else 0.0
            dec.append(
                dict(
                    arm=arm,
                    t=t,
                    choice=k,
                    seat=node["alias"] if node else "KEEP",
                    positive=n,
                    opportunity=n > 0,
                    replace=bool(k),
                    good=delta > 1e-10,
                    bad=delta < -1e-10,
                    missed=k is None and n > 0,
                    delta=delta,
                )
            )
        orders = pd.concat(parts)
        d = pd.concat(
            [
                simulate(data, p, orders.loc[idx[a:b]], a, b, True).assign(fold=fold)
                for fold, (_, a, b) in cal.items()
            ]
        )
        check(len(d) == 479)
        daily[arm] = d
        out[arm] = dict(
            metrics=summary(d),
            vs_base=paired(daily["B0"], d),
            **{
                k: sum(int(r[k]) for r in dec)
                for k in ("positive", "opportunity", "replace", "good", "bad", "missed")
            },
        )
        detail.extend(dec)
        print(
            arm,
            out[arm]["positive"],
            out[arm]["opportunity"],
            out[arm]["bad"],
            out[arm]["good"],
            d.net_bp.sum(),
            flush=True,
        )
    OUT.mkdir(exist_ok=True, parents=True)
    check(abs(daily["B0"].net_bp.sum() - 135.9880534755314) < 1e-7)
    seal(OUT / "online.json", out)
    pd.DataFrame(detail).to_csv(OUT / "online_choices.csv", index=False)
    pd.concat(daily, names=["arm", "signal"]).to_csv(OUT / "online_daily.csv")
