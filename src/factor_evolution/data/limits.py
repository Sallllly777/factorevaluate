"""Conservative opening-price screen for raw mainland A-share bars in 2022–2025.

The inputs are the published open and reference price, plus trading and risk-warning
status assumed known at the opening. These flags belong to execution diagnostics,
never to the preceding close's selection. A passing direction does not imply a fill.
"""
import numpy as np
import pandas as pd


def _cents(prices):
    """Reject off-tick quotes. Bound the intermediate integer product for invalid data."""
    values = prices.to_numpy(dtype=float, na_value=np.nan) * 100
    rounded = np.rint(values)
    good = (rounded >= 1) & (rounded < 10**14) & np.isclose(values, rounded, rtol=0, atol=1e-7)
    return np.where(good, rounded, 0).astype(np.int64)


def screen_limits(bars, sessions, ipo_dates=None):
    """Return one row per supplied (symbol, date), with a fail-closed directional screen.

    Optional boolean column limit_exception marks known event or special-regime days.
    Optional ipo_dates is a symbol-indexed Series of listing dates (missing is OK).
    Absent rows are not inferred: use fill_value=False for permits after reindexing.
    Applies only the price/trading screen. ST investment bans, inventory, T+1 and
    borrow constraints are separate. Never use same-day volume, high, low or close.
    """
    idx = bars.index
    calendar = pd.DatetimeIndex(sessions)
    if (idx.names != ["symbol", "date"] or not idx.is_unique or not idx.is_monotonic_increasing
            or not calendar.is_unique or not calendar.is_monotonic_increasing or calendar.hasnans
            or calendar.tz is not None or not calendar.equals(calendar.normalize())):
        raise ValueError("Expected sorted unique symbol/date bars and a local session calendar")
    dates = idx.get_level_values("date")
    ordinal = calendar.get_indexer(dates)
    if (ordinal < 0).any():
        raise ValueError("Bar date outside session calendar")
    if not {"open", "preclose", "is_st", "trading"}.issubset(bars.columns):
        raise ValueError("Raw open, preclose, trading and is_st required")

    # Without listing dates, quarantine the first five observations per stretch.
    # The 30-day margin is a conservative sample-start policy, not an exchange rule.
    symbol = idx.get_level_values("symbol")
    step = pd.Series(ordinal, index=idx).groupby(level="symbol").diff()
    age = step.groupby(step.ne(1).cumsum()).cumcount().to_numpy()
    initial = age < 5
    if ipo_dates is not None and len(calendar):
        if not isinstance(ipo_dates, pd.Series) or not ipo_dates.index.is_unique:
            raise ValueError("Expected a uniquely symbol-indexed IPO date series")
        listed = pd.DatetimeIndex(pd.to_datetime(ipo_dates.reindex(symbol)))
        if listed.tz is not None:
            raise ValueError("Use exchange-local IPO dates")
        seasoned = listed < calendar[0] - pd.Timedelta(days=30)
        initial &= ~(seasoned & (age == ordinal))
        initial |= dates < listed
    suspended = bars.trading.eq(0).fillna(False).to_numpy(dtype=bool)
    resumed = bars.trading.groupby(level="symbol").shift().eq(0).fillna(False).to_numpy(dtype=bool)
    invalid_status = ~(bars.trading.isin([0, 1]) & bars.is_st.isin([0, 1])).to_numpy(dtype=bool)
    exception = np.zeros(len(bars), dtype=bool)
    if "limit_exception" in bars:
        exception = ~bars.limit_exception.eq(False).fillna(False).to_numpy(dtype=bool)

    main = symbol.str.fullmatch(r"(?:SH60[0135]|SZ00[0-3])\d{3}", na=False)
    growth = symbol.str.fullmatch(r"(?:SH688|SZ30[012])\d{3}", na=False)
    st = bars.is_st.eq(1).fillna(False).to_numpy(dtype=bool)
    pct = np.select([growth, main & st, main], [20, 5, 10], default=0)
    ref = _cents(bars.preclose)
    opening = _cents(bars.open)
    # Exchange half-up rounding on the final price, not on the size of the move.
    upper = np.maximum(ref + 1, (ref * (100 + pct) + 50) // 100)
    lower = np.maximum(1, np.minimum(ref - 1, (ref * (100 - pct) + 50) // 100))
    reason = np.select(
        [suspended, (dates.year < 2022) | (dates.year > 2025), pct == 0, invalid_status,
         exception, initial, resumed, ref == 0, opening == 0, (opening > upper) | (opening < lower)],
        ["suspended", "unsupported_date", "unsupported_board", "invalid_status", "exception",
         "history_unverified", "resumption", "invalid_reference", "invalid_open", "outside_band"],
        default="estimated",
    )
    estimated = reason == "estimated"
    at_upper = estimated & (opening == upper)
    at_lower = estimated & (opening == lower)
    return pd.DataFrame({
        "reason": reason,
        "estimated": estimated,
        "unknown": ~(estimated | suspended),
        "suspended": suspended,
        "rate": np.where(estimated, pct / 100, np.nan),
        "upper": np.where(estimated, upper / 100, np.nan),
        "lower": np.where(estimated, lower / 100, np.nan),
        "at_upper": at_upper,
        "at_lower": at_lower,
        "buy_allowed": estimated & ~at_upper,
        "sell_allowed": estimated & ~at_lower,
    }, index=idx)
