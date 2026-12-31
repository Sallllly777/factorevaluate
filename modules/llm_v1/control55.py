"""5C.3c decision rules. Only closed daily observations may affect risk or retirement."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(".local/llm_v1/study53c")
OUT = Path("reports/llm_v1/study53c")
CONFIG = dict(
    version="5C.3c-v1",
    lag=2,
    lookback=120,
    peak_window=60,
    short=20,
    drawdown_start=1.0,
    drawdown_end=2.0,
    floor=0.25,
    vol_trigger=1.25,
    weight_step=0.15,
    static=0.75,
    trial_fraction=0.25,
    styles=["vol20", "log_amount20"],
    smooth_days=5,
    retire_after=2,
    rest=2,
    model_calls=0,
)


def risk_path(net):
    """At close i the last available shadow observation is from signal i-2."""
    if not np.isfinite(net).all():
        raise ValueError("Missing daily pnl")
    x = net.shift(CONFIG["lag"])
    nav = x.cumsum()
    dd = nav.rolling(60).max() - nav
    sig = x.rolling(120).std(ddof=1).clip(lower=1)
    depth = dd / (sig * np.sqrt(20))
    ratio = x.rolling(20).std(ddof=1) / sig
    # Clipped drawdown response and volatility cap; gradual changes limit churn.
    desired = pd.DataFrame(dict(DD=(2 - depth).clip(0.25, 1), Vol=(1.25 / ratio).clip(0.25, 1))).fillna(
        1.0
    )
    desired["Risk"] = desired.min(axis=1)
    trace = pd.DataFrame(dict(drawdown=dd, sigma=sig, depth=depth, ratio=ratio))
    for k in desired:
        level = 1.0
        scale = []
        for v in desired[k]:
            level = max(level - 0.15, min(level + 0.15, v))
            scale.append(level)
        trace[k] = scale
    return trace


def diversify(exp):
    """Two consecutive research slots at most, then two periods of rest. No weak fallback."""
    seeds = exp["seeds"]
    count = Counter()
    family = Counter()
    until = {}
    last = None
    streak = 0
    result = {}
    for i, (t, r) in enumerate(exp["ranks"].items()):
        strong = [k for k, x in r["stats"].items() if x["strong"]]
        available = [k for k in strong if i >= until.get(k, 0)]

        def priority(k, count=count, family=family, r=r):
            return (family[seeds[k]["family"]], count[k], -r["stats"][k]["score"], k)

        pick = min(available, key=priority) if available else None
        reason = "selected" if pick else "cooldown" if strong else "no_strong"
        result[t] = dict(
            previous=r["new"],
            selected=pick,
            reason=reason,
            eligible=strong,
            excluded=sorted(set(strong) - set(available)),
            cutoff=r["stop"],
        )
        if pick:
            count[pick] += 1
            family[seeds[pick]["family"]] += 1
            streak = streak + 1 if last == pick else 1
            if streak >= CONFIG["retire_after"]:
                until[pick] = i + CONFIG["rest"] + 1
                streak = 0
        else:
            streak = 0
        last = pick
    return result


class Router:
    """Reuse structures, not scores or future decisions. An unknown edit is queued offline."""

    def __init__(self, recipes):
        self.recipes = recipes
        self.entries = {}
        self.events = []

    def resolve(self, parent, operation):
        key = (parent, operation)
        if key in self.entries:
            state = "cached"
        elif operation in self.recipes:
            self.entries[key] = self.recipes[operation](parent)
            state = "rule"
        else:
            state = "pending"
        self.events.append(dict(parent=parent, operation=operation, state=state))
        return self.entries.get(key)
