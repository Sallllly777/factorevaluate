"""Daily rows use exchange-local session dates, never UTC midnight as an event timestamp."""

import re

import numpy as np
import pandas as pd

from .feeds import OHLC, Feed

PRICE = (*OHLC, "preclose", "vwap", "adj_close", "dividends")
UNITS = {
    **dict.fromkeys(PRICE, "price"),
    "volume": "shares",
    "amount": "money",
    "stock_splits": "ratio",
    "is_st": "flag",
    "trading": "flag",
}
# Historical adjusted prices can embed future actions. Do not expose them to formulas.
FEATURES = set(UNITS) - {"stock_splits", "adj_close", "dividends", "trading"}
MARKETS = {"cn": ("CNY", "Asia/Shanghai"), "us": ("USD", "America/New_York")}


def validate(feed: Feed):
    calendar = feed.sessions
    if (
        calendar.empty
        or calendar.tz
        or calendar.hasnans
        or not calendar.equals(calendar.normalize())
        or not calendar.is_monotonic_increasing
        or not calendar.is_unique
    ):
        raise ValueError("Invalid trading calendar")
    market = feed.metadata["market"]
    currency, tz = MARKETS[market]
    pattern = r"(SH|SZ|BJ)[0-9]{6}" if market == "cn" else r"[A-Z][A-Z0-9-]{0,13}"
    if any(
        not re.fullmatch(pattern, s) or re.fullmatch("CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", s)
        for s in feed.symbols
    ):
        raise ValueError("Unsafe ticker")
    df = feed.bars.copy()
    df["date"] = pd.to_datetime(df.date)
    if (
        df.empty
        or not df.date.isin(calendar).all()
        or sorted(df.symbol.unique()) != sorted(feed.symbols)
    ):
        raise ValueError("Universe or calendar mismatch")
    df = df.set_index(["symbol", "date"], verify_integrity=True).sort_index()
    if set(df) - UNITS.keys() or {*OHLC, "volume"} - set(df):
        raise ValueError("Unexpected bar fields")
    df = df.astype("float64")
    if np.isinf(df.values).any():
        raise ValueError("Nonfinite value")
    for name in ("trading", "is_st"):
        if name in df and not df[name].isin([0, 1]).all():
            raise ValueError(f"Invalid flag {name}")
    inferred = "trading" not in df
    if inferred:
        df["trading"] = df.volume.gt(0).astype(float)
    if (df[[x for x in ("amount", "volume") if x in df]] < 0).any().any():
        raise ValueError("Negative quantity")
    live = df.trading.eq(1) & df.volume.gt(0)
    invalid = (
        df[OHLC].isna().any(axis=1)
        | df.low.le(0)
        | df.low.gt(df.high)
        | df.high.lt(df[["open", "close"]].max(axis=1))
        | df.low.gt(df[["open", "close"]].min(axis=1))
    )
    if (invalid & live).any():
        raise ValueError(f"Invalid OHLC at {df.index[invalid & live][0]}")
    if not live.any():
        raise ValueError("No active bars")
    fields = sorted(set(df) & FEATURES)
    meta = dict(
        schema=1,
        **feed.metadata,
        frequency="day",
        timezone=tz,
        currency=currency,
        session_range=[calendar[0].date().isoformat(), calendar[-1].date().isoformat()],
        sessions=len(calendar),
        symbols=sorted(feed.symbols),
        rows=len(df),
        active=int(live.sum()),
        inactive=int((~live).sum()),
        absent=len(calendar) * len(feed.symbols) - len(df),
        trading_inferred=inferred,
        availability="assume historical daily bar known after session close, revisions unavailable",
        mask="trading==1 and volume>0",
        missing={k: int(v) for k, v in df.isna().sum().items()},
        units={k: UNITS[k] for k in df},
        fields=fields,
    )
    features = df[fields].copy()
    features.loc[~live, :] = np.nan
    return df, features, meta
