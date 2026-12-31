"""6C. Daily accounting and matched counterfactuals, in bp of fixed one-side capital."""

from collections import defaultdict
from math import sqrt
from statistics import mean, stdev

from .replay import G, check, rows


def tape(pool):
    paths = defaultdict(list)
    calendar = {}
    ordinal = {}
    for r in rows(G + pool + "_daily.csv"):
        signal = r["signal"]
        dates = [signal, r["entry"], r["valuation"], r["period"], r["fold"]]
        check(calendar.setdefault(signal, dates) == dates and signal < dates[1] < dates[2], "clock")
        data = paths[r["arm"]]
        check(ordinal.setdefault(signal, len(ordinal)) == len(data), "path dates")
        data.append(
            [
                float(r["gross_bp"]),
                float(r["traded"]),
                int(r["blocked_buy"]),
                int(r["blocked_sell"]),
                float(r["gross_position"]),
                float(r.get("stale") or 0),
            ]
        )
    check(
        list(calendar) == sorted(calendar) and all(len(x) == len(calendar) for x in paths.values()),
        "alignment",
    )
    return {"days": list(calendar.values()), "paths": dict(paths)}


def stats(daily):
    pnl = [r["net"] for r in daily]
    spread = [r["delta"] for r in daily]
    nav = high = dd = 0.0
    top = trough = peak = -1
    span = 0
    for i, x in enumerate(pnl):
        nav += x
        if nav >= high:
            high, top = nav, i
        if high - nav > dd:
            dd, peak, trough = high - nav, top, i
        span = max(span, i - top)
    vol = stdev(pnl) if len(pnl) > 1 else 0
    return {
        "net": nav,
        "gross": sum(r["gross"] for r in daily),
        "fees": sum(r["cost"] for r in daily),
        "delta": sum(spread),
        "days": len(pnl),
        "dd": dd,
        "peak": daily[peak]["valuation"] if peak >= 0 else None,
        "trough": daily[trough]["valuation"] if trough >= 0 else None,
        "longest_underwater": span,
        "annual_vol_bp": vol * sqrt(252),
        "sharpe": mean(pnl) / vol * sqrt(252) if vol > 1e-10 else None,
        "worst": min(pnl),
        "positive_days": sum(x > 0 for x in pnl),
    }


def analysis(cfg, data, source=None):
    sample = cfg["sample"]
    screen = source or tape(sample)
    fee = cfg["fee"]

    def keys(mode, policy="fixed", rep="mean"):
        selection = [
            r["arm"]
            for r in data["mapping"]
            if (r["mode"], r["policy"], r["weight"]) == (mode, policy, str(cfg["weight"]))
            and rep in ("mean", r["rep"])
        ]
        check(selection, "absent control")
        return selection

    ref = "memory" if sample == "old400" else "rule"
    arms = [
        keys(ref),
        keys("one"),
        keys("rule"),
        keys(cfg["mode"], "fixed", cfg["rep"]),
        keys(cfg["mode"], cfg["policy"], cfg["rep"]),
    ]
    names = ["one_vs_ref", "second_slot", "proposal", "selection"]
    daily = []
    annual = defaultdict(list)
    periods = defaultdict(float)
    for i, (sig, entry, val, period, fold) in enumerate(screen["days"]):

        def row(ks, i=i):
            block = [screen["paths"][k][i] for k in ks]
            return [sum(v) / len(v) for v in zip(*block, strict=True)]

        parts = [row(group) for group in arms]
        nets = [v[0] - fee * v[1] for v in parts]
        gross, traded, buy, sell, position, stale = parts[-1]
        delta = nets[-1] - nets[0]
        attribution = {k: nets[j + 1] - nets[j] for j, k in enumerate(names)}
        risk = dict(
            signal=sig,
            entry=entry,
            valuation=val,
            fold=fold,
            period=period,
            gross=gross,
            net=nets[-1],
            cost=traded * fee,
            traded=traded,
            blocked_buy=buy,
            blocked_sell=sell,
            gross_position=position,
            stale=stale,
            reference=nets[0],
            delta=delta,
            **attribution,
            gross_delta=gross - parts[0][0],
            execution_saving=fee * (parts[0][1] - traded),
        )
        check(
            abs(delta - sum(attribution.values())) < 1e-7
            and abs(delta - risk["gross_delta"] - risk["execution_saving"]) < 1e-7,
            "attribution mismatch",
        )
        daily.append(risk)
        annual[sig[:4]].append(risk)
        periods[period] += delta
    components = {k: sum(d[k] for d in daily) for k in names + ["gross_delta", "execution_saving"]}
    total = stats(daily)
    return {
        "daily": daily,
        "risk": total,
        "annual": {y: stats(v) for y, v in annual.items()},
        "components": components,
        "reference": ref,
        "without_best": total["delta"] - max(periods.values()),
        "fee_stress": {
            str(k): total["gross"] - k * sum(x["traded"] for x in daily) for k in [0, 5, 10, 15]
        },
        "billing_batch_5g": data["billing"],
    }
