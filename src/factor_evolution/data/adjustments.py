"""Daily adjustment factors derived from raw BaoStock bars, with no future anchor."""
import numpy as np
import pandas as pd

from .schema import PRICE

METHOD = "bao-reference-chain-v1"
BASIS = "dynamic_qfq"


def reference_chain(bars: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.Series:
    """F[first]=1, then F[t]=F[t-1]*close[t-1]/reference[t], independently per stock.

    Keep suspension records for chaining. A missing session inside a series cannot
    be interpreted as 'no corporate action'. Starts and ends may differ by stock.
    """
    if "preclose" not in bars or not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError("Expected sorted, unique raw bars including preclose")
    days = sessions.get_indexer(bars.index.get_level_values("date"))
    positions = pd.Series(days, index=bars.index)
    jumps = positions.groupby(level="symbol").diff()
    if (days < 0).any() or not jumps.dropna().eq(1).all():
        raise ValueError("Cannot chain across an internal calendar gap")
    prev = bars.close.groupby(level="symbol").shift()
    invalid = (~np.isfinite(bars.close) | bars.close.le(0) |
               (jumps.notna() & (~np.isfinite(bars.preclose) | bars.preclose.le(0))))
    if invalid.any():
        raise ValueError(f"Invalid adjustment input at {bars.index[invalid][0]}")
    steps = prev.div(bars.preclose.where(jumps.notna())).where(jumps.notna(), 1.0)
    factors = steps.groupby(level="symbol").cumprod()
    if not (np.isfinite(factors) & factors.gt(0)).all():
        raise ValueError("Invalid adjustment multiplier")
    return factors.rename("adj_factor")


def attach_factors(bars, sessions, meta):
    if meta["market"] != "cn" or meta["source"] != "baostock" or meta["basis"] != "unadjusted":
        return
    factors = reference_chain(bars, sessions)
    changed = factors.groupby(level="symbol").diff().fillna(0).ne(0)
    bars["adj_factor"] = factors
    meta["schema"] = 2
    meta["units"]["adj_factor"] = "ratio"
    meta["missing"]["adj_factor"] = 0
    meta["adjustment"] = {
        "method": METHOD,
        "normalization": "one at first observed session per security",
        "effective_at": "session close",
        "changes": int(changed.sum()),
        "symbols_changed": int(changed.groupby(level="symbol").any().sum()),
        "storage": "bars.parquet",
        "price_fields": sorted(set(PRICE).intersection(meta["fields"])),
        "volume_and_amount": "as reported",
        "provenance": "inferred from reference prices, not verified corporate actions",
    }


def price_window(raw, factors, as_of, history=None):
    """Re-express the last history+1 sessions using only the chosen day's information."""
    anchor = pd.Timestamp(as_of)
    if anchor not in factors.index:
        raise ValueError("Anchor must be a trading session")
    if history is not None and (type(history) is not int or history < 0):
        raise ValueError("History must be a nonnegative integer")
    stop = factors.index.get_loc(anchor) + 1
    span = slice(0 if history is None else max(0, stop - history - 1), stop)
    f = factors.iloc[span]
    # Retain the last known scale of histories ending before T. Never fill any quotes.
    base = f.iloc[-1]
    if base.isna().any():
        base = f.ffill().iloc[-1]
    scale = f.div(base, axis="columns")
    result = {}
    for name, panel in raw.items():
        if not factors.index.equals(panel.index) or not factors.columns.equals(panel.columns):
            raise ValueError("Factor / raw panel axes differ")
        values = panel.iloc[span]
        result[name] = values * scale if name in PRICE else values.copy()
    return result


def adjusted_open_label(raw_open, factors):
    """Next-open to following-open return, with only the held interval's adjustment.

    Evaluation only. This label and the adjustment chain are not formula fields.
    """
    if not factors.index.equals(raw_open.index) or not factors.columns.equals(raw_open.columns):
        raise ValueError("Factor / open axes differ")
    entry, exit_ = raw_open.shift(-1), raw_open.shift(-2)
    growth = factors.shift(-2).div(factors.shift(-1))
    return exit_.div(entry.where(entry > 0)).mul(growth) - 1
