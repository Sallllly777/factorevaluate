"""Evaluate historical prices in each signal day's units. No global end-date scaling."""

import pandas as pd

from ..data.adjustments import price_window
from ..data.schema import PRICE
from .derived import DERIVED_PRICES
from .engine import Result, evaluate
from .state import staged

PRICE_FIELDS = set(PRICE) | DERIVED_PRICES


def _requires_window(plan):
    """Fast path only when every historical price operand has a proven shortcut."""
    depends = {}
    for n in plan.order:
        sensitive = n.field in PRICE_FIELDS or any(depends[a.digest] for a in n.args)
        if n.op and sensitive:
            # Common positive scaling cancels in (close-low)/(high-low) for same-day fields.
            if n.op.key == ("close_location", 1) and all(a.field in PRICE_FIELDS for a in n.args):
                sensitive = False
            elif n.op.history(n.args) and (
                n.op.key not in (("delay", 1), ("delta", 1)) or n.args[0].field not in PRICE_FIELDS
            ):
                return True
        depends[n.digest] = sensitive
    return False


def signal_window(raw, factors, day, depth):
    """Historical input in today's price basis including registered price recipes."""
    window = price_window(raw, factors, day, depth)
    for name in DERIVED_PRICES.intersection(raw):
        f = factors.loc[window[name].index]
        window[name] = window[name] * f.div(f.ffill().iloc[-1], axis="columns")
    return window


def dynamic_evaluate(plans, raw, factors, native=None, eligible=None, *, member=None):
    active = raw["close"].notna()
    if not factors.index.equals(active.index) or not factors.columns.equals(active.columns):
        raise ValueError("Factor and price axes differ")
    if (active & factors.isna()).any().any():
        raise ValueError("Unadjustable active quote")
    if member is not None:
        if (
            not member.index.equals(active.index)
            or not member.columns.equals(active.columns)
            or not member.dtypes.eq(bool).all()
        ):
            raise ValueError("Expected aligned boolean membership mask")
        eligible = member if eligible is None else eligible & member
    if any(p.stateful for p in plans.values()):
        return staged(
            plans,
            lambda batch: dynamic_evaluate(batch, raw, factors, native, eligible),
            active,
            member,
            eligible,
        )
    slow = {k: p for k, p in plans.items() if _requires_window(p)}
    fast = {k: p for k, p in plans.items() if k not in slow}
    overrides = dict(native or {})
    for p in fast.values():
        for n in p.order:
            if not n.op or n.op.key not in (("delay", 1), ("delta", 1)):
                continue
            field = n.args[0].field
            if field in PRICE_FIELDS and n.digest not in overrides:
                lag = n.args[1].value
                x = raw[field]
                past = x.shift(lag) * (factors.shift(lag) / factors)
                overrides[n.digest] = past if n.op.name == "delay" else x - past
    result = evaluate(fast, raw, active, overrides, eligible) if fast else Result({}, {}, 0)
    if slow:
        # For arbitrary nested expressions evaluate their full dependency windows at T.
        # In particular, cs_rank inside a rolling expression must see the T-adjusted history.
        depth = max(p.root.history for p in slow.values())
        rows = {key: [] for key in slow}
        for day in active.index:
            window = signal_window(raw, factors, day, depth)
            subset = None if eligible is None else eligible.loc[window["close"].index]
            part = evaluate(
                slow, window, active=window["close"].notna(), eligible=subset, calendar=active.index
            )
            for key, panel in part.signals.items():
                rows[key].append(panel.iloc[-1:])
        result.signals.update({k: pd.concat(v) for k, v in rows.items()})
        result.diagnostics["window_replay"] = {
            "formulas": list(slow),
            "dates": len(active),
            "history": depth,
        }
        result.computed += part.computed * len(active)
    return result
