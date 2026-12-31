"""Signed, paired marginal evidence. All returns on fixed single-side capital, in bp."""

from dataclasses import dataclass
from math import erfc, sqrt

import numpy as np
import pandas as pd

from .replay import replay
from .scores import quintile_target


@dataclass
class Account:
    daily: pd.DataFrame
    held: np.ndarray
    blocked: list
    events: list
    context: str


def mix(base, x, w=0.2, center=False):
    if not base.index.equals(x.index) or not base.columns.equals(x.columns) or not 0 < w < 1:
        raise ValueError("Incompatible mixture")
    if center:
        return base + w * (x - 0.5).fillna(0)
    return ((1 - w) * base + w * x).where(x.notna(), base)


def edit(scores, weights, op, key, other=None, w=0.2):
    """Controlled add, remove, replace and multiplicative interaction on frozen score ranks."""
    weights = dict(weights)
    if not weights or min(weights.values()) <= 0 or not np.isclose(sum(weights.values()), 1):
        raise ValueError("Weights must form a simplex")

    def total():
        return sum(scores[k] * v for k, v in weights.items()) / sum(weights.values())

    old = total()
    if op in ("add", "interaction") and key not in weights:
        new = mix(old, scores[key], w) if op == "add" else old * scores[key]
    elif op == "remove" and key in weights and len(weights) > 1:
        del weights[key]
        new = total()
    elif op == "replace" and key in weights and other in scores and other not in weights:
        weights[other] = weights.pop(key)
        new = total()
    else:
        raise ValueError("Invalid contrast")
    return old, new


def simulate(data, score, start, stop, context, *, mask=None):
    m = data["mask"] if mask is None else mask
    valid = m & np.isfinite(score)
    target = quintile_target(score, valid)
    held = []
    daily, ledger, blocked = replay(
        target,
        data["size"],
        data["market"],
        data["permits"],
        start,
        stop=stop,
        cost_bp=5.0,
        positions=held,
        trace=True,
    )
    held = np.array(held)
    for k, x in data["risk"].items():
        if k == "industry":
            continue
        z = x.where(m)
        scale = z.std(axis=1, ddof=0)
        h = (
            (z.sub(z.mean(axis=1), axis=0).div(scale.where(scale > 0), axis=0))
            .iloc[start:stop]
            .to_numpy(float)
        )
        daily[k + "_abs"] = abs(np.nansum(held * h, axis=1))
        daily[k + "_missing"] = np.sum(np.where(np.isfinite(h), 0, abs(held)), axis=1)
    groups = data["risk"]["industry"].iloc[start:stop].fillna("unknown")
    codes, _ = pd.factorize(groups.to_numpy().ravel())
    group_count = int(codes.max() + 1)
    idx = codes + np.repeat(np.arange(len(daily)) * group_count, len(groups.columns))
    exposure = np.bincount(idx, held.ravel(), minlength=len(daily) * group_count).reshape(
        len(daily), -1
    )
    daily["industry_l1"] = abs(exposure).sum(axis=1)
    return Account(daily, held, blocked, ledger, context)


def drawdown(series):
    v = np.r_[0.0, np.cumsum(np.asarray(series))]
    return float(np.max(np.maximum.accumulate(v) - v))


def summary(x):
    fields = ["net_bp", "gross_bp", "traded", "size_z", "gap_l1", "industry_l1", "long", "short"]
    fields += [k for k in x if k.endswith(("_abs", "_missing"))]
    return {
        **{k: float(x[k].mean()) for k in fields if k in x},
        "days": len(x),
        "drawdown_bp": drawdown(x.net_bp),
        "vol_bp": float(x.net_bp.std(ddof=0)),
        "blocked": int(x.blocked_buy.sum() + x.blocked_sell.sum()),
    }


def uncertainty(delta):
    x = delta.to_numpy()
    u = x - x.mean()
    v = u @ u + 2 * sum((1 - j / 6) * (u[j:] @ u[:-j]) for j in range(1, min(len(u), 6)))
    se = sqrt(max(0, v)) / len(x)
    p = erfc(abs(x.mean()) / (sqrt(2) * se)) if se > 0 else None
    monthly = delta.groupby(delta.index.to_period("M")).agg(["sum", "count"])
    ci = None
    if len(monthly) >= 4:
        m = monthly.to_numpy()
        samples = np.random.default_rng(42).integers(len(m), size=(2000, len(m)))
        totals = m[samples].sum(axis=1)
        ci = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist()
    return {
        "ci95": [float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)],
        "p": p,
        "month_ci95": ci,
    }


def holm(rows):
    ceiling = 0
    for i, row in enumerate(sorted(rows, key=lambda x: x["p"] if x["p"] is not None else 1)):
        if row["p"] is None:
            row["holm"] = None
        else:
            ceiling = max(ceiling, min(1, (len(rows) - i) * row["p"]))
            row["holm"] = ceiling


def compare(left, right):
    a, b = left.daily, right.daily
    if (
        left.context != right.context
        or not len(a)
        or not a.index.is_unique
        or not a.index.is_monotonic_increasing
        or not a.index.equals(b.index)
        or not a[["entry", "valuation"]].equals(b[["entry", "valuation"]])
    ):
        raise ValueError("Context, mask or dates differ")
    for frame in (a, b):
        if not np.allclose(frame.net_bp, frame.gross_bp - 5 * frame.traded, atol=1e-9, rtol=0):
            raise ValueError("Unmatched execution fees")
    delta = b.net_bp - a.net_bp
    g = b.gross_bp - a.gross_bp
    t = b.traded - a.traded
    if not np.allclose(delta, g - 5 * t):
        raise ValueError("Spread identity failed")
    return dict(
        control=summary(a),
        treatment=summary(b),
        gross=float(g.mean()),
        cost=float(5 * t.mean()),
        net=float(delta.mean()),
        **uncertainty(delta),
        fee_sensitivity={str(f): float((g - f * t).mean()) for f in (0, 5, 10)},
        break_even_bp=float(g.mean() / t.mean()) if t.mean() > 1e-10 and g.mean() > 0 else None,
        annual={str(year): float(v.mean()) for year, v in delta.groupby(delta.index.year)},
        down_day_bp=float(delta[a.net_bp < 0].mean()) if (a.net_bp < 0).any() else None,
        status="historical_only",
    )
