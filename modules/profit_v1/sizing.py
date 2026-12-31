"""All changes are funded out of B0. The absolute guard is never relaxed for EV."""

import numpy as np
from archive_d4 import check
from portfolio_d3 import allowed
from protocol_d3 import hard


def decide(r, model, history, method):
    base = dict(r["base"])
    items = {**r["extras"], **{z["key"]: z for z in r["candidates"]}}
    terminal = r["pool"] != "Wide"
    check(all(x["maturity"] < r["first"] for x in history))
    menu = []
    for z in r["candidates"]:
        k = z["key"]
        if terminal and z["slot"] != 3:
            continue
        if not allowed(z, base, items) or hard(z):
            continue
        v = model[k]
        check(v["last"] < r["first"])
        warm = v["n"] >= 18
        net = v["net"] if warm else 0.0
        # Approximate incremental fee for a further 5bp per side, calibrated with review turnover.
        extra = 0.5 * max(0, v["fee"]) + 0.5 * max(0, z["turn"]) * 0.25 * 20 * 5
        penalize = method in ["cost", "confirm"]
        score = net - extra if penalize else net
        if method == "prob":
            score = (v["p"] - 0.5) * 40
        if not terminal and (not warm or score <= 0 or (z["veto"] and score < 1.5)):
            continue
        menu.append((score, k, extra))
    if not menu:
        return base, dict(selected="", added=0.0, reason="guard", confirmed=False)
    score, k, extra = max(menu)
    z = items[k]
    v = model[k]
    # Residual standard deviation is measured against the benchmark, including co-movement
    # with any retained sleeves. Budget a maximum 10bp/day increase in tracking error.
    core = sum((w * np.array(items[q]["series"]) for q, w in base.items()), np.zeros(120))
    s = np.asarray(z["series"])
    risk = float(max(0, np.std(core + 0.25 * s) - np.std(core)) / 0.25)
    scale = min(1.0, 30 / max(risk, 1.0), 1.0 / (1 + max(0, z["risk"])))
    prior = [x for x in history if x["held"] and x["key"] == k]
    confirmed = bool(prior and prior[-1]["y"] > 0 and prior[-1]["pilot_live"] > 0)
    if method == "small":
        w = 0.15
    elif method == "cap":
        w = 0.35
    elif method in ("prob", "fixed"):
        w = 0.075
    else:
        # Maintain a terminal allocation prior. Negative forecasts taper it rather than flipping.
        unit = float(np.clip(score / max(v["loss"], 10.0), -1, 1))
        w = 0.25 + 0.15 * unit if terminal else 0.05 + 0.25 * unit
        if method in ("risk", "cost", "confirm"):
            w = min(w * scale, 10 / max(risk, 1))
        if method == "confirm":
            count = 0
            for x in reversed(prior):
                if x["y"] <= 0 or x["pilot_live"] <= 0:
                    break
                count += 1
            w = min(
                w + 0.05 * min(count, 2),
                (0.25 if terminal else 0.075) + 0.05 * min(count, 2),
                10 / max(risk, 1),
            )
    amount = min(w, z["cap"], 0.5 - sum(base.values()))
    if amount < 0.025:
        return base, dict(selected="", added=0.0, reason="budget", confirmed=False)
    base[k] = float(amount)
    return base, dict(
        selected=k,
        added=float(amount),
        reason=method,
        confirmed=confirmed,
        net_hat=v["net"],
        score=score,
        risk=risk,
        incremental_fee=extra,
        soft=z["veto"],
    )


def lagged_scale(tape):
    # Exclude even the mark arriving on the signal date; only previously settled B0 results.
    vol = tape.net_bp.rolling(20).std(ddof=0)
    factor = (1000 / np.sqrt(252) / vol.clip(lower=1)).clip(0.5, 1.0).rolling(5, min_periods=1).mean()
    out = {}
    for x in tape.itertuples():
        known = tape.valuation < x.signal
        seen = factor[known].dropna()
        out[x.signal] = (
            float(seen.iloc[-1]) if len(seen) else 1.0,
            tape.valuation[known].max() if known.any() else "",
        )
    return out


class Budget:
    def __init__(self, e, scale):
        self.engine = e
        self.scale = scale

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def orders(self, t, parts):
        return self.engine.orders(t, parts) * self.scale[t][:, None]
