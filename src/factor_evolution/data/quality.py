"""End-of-day research eligibility. No forward fill or economic exit assumptions."""
import pandas as pd

POLICIES = ("baseline", "no_st", "omit_large", "no_st_omit_large")


def daily_quality(bars, dates, symbols):
    grid = pd.MultiIndex.from_product([symbols, dates], names=["symbol", "date"])
    if not bars.index.is_unique or len(bars.index.difference(grid)):
        raise ValueError("Quotes outside declared universe or calendar")
    b = bars.reindex(grid)
    q = pd.DataFrame(index=grid)
    q["missing"] = ~grid.isin(bars.index)
    q["suspended"] = b.trading.eq(0)
    q["no_volume"] = b.trading.eq(1) & ~b.volume.gt(0)
    q["active"] = b.trading.eq(1) & b.volume.gt(0)
    if not q.sum(axis=1).eq(1).all():
        raise ValueError("Incomplete trading state")
    if not b.loc[~q.missing, "is_st"].isin([0, 1]).all():
        raise ValueError("Missing ST flags")
    q["st"] = b.is_st.eq(1)
    q["flat"] = q.active & b.high.eq(b.low)
    q["invalid_reference"] = q.active & ~b.preclose.gt(0)
    q["move"] = (b.close / b.preclose.where(b.preclose.gt(0)) - 1).where(q.active)
    # A triage threshold only, not an exchange limit. Account for price rounding.
    q["large_move"] = q.move.abs().gt(.15 + 1e-12)
    previous = b.close.groupby(level="symbol").shift()
    q["reference_change"] = previous.notna() & b.preclose.notna() & previous.ne(b.preclose)
    q["raw_jump_only"] = q.active & (b.close / previous - 1).abs().gt(.15 + 1e-12) & ~q.large_move
    q["resume"] = q.active & q.suspended.groupby(level="symbol").shift(fill_value=False)
    q["exit_only"] = q.active & q.st
    q["eligible"] = q.active & ~q.st & ~q.invalid_reference
    return q


def star_move_review(q, bars):
    """Triage flagged STAR closes against a normal 20% reference band, not trade flags."""
    from decimal import Decimal, ROUND_HALF_UP
    check = q[q.large_move & q.index.get_level_values("symbol").str.startswith("SH688")]
    table = check[["move"]].join(bars[["close", "preclose"]])
    def limit(x, multiple):
        return (Decimal(str(x)) * Decimal(multiple)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    closing = table.close.map(lambda x: limit(x,"1"))
    low = table.preclose.map(lambda x: limit(x,"0.8"))
    high = table.preclose.map(lambda x: limit(x,"1.2"))
    table["lower"] = low
    table["upper"] = high
    table["outside"] = (closing < low) | (closing > high)
    table["at_bound"] = (closing == low) | (closing == high)
    return table


def selection(q, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown daily policy")
    valid = (q.eligible if policy.startswith("no_st") else q.active).copy()
    if policy.endswith("omit_large"):
        valid &= ~q.large_move
    return valid.unstack("symbol")


def summarize(q):
    flags = q.drop(columns="move")
    return {**{k: int(v) for k, v in flags.sum().items()},
            "st_symbols": int(q.st.groupby(level="symbol").any().sum()),
            "st_and_large": int((q.st & q.large_move).sum()),
            "slots": len(q), "rows": int((~q.missing).sum())}


def constrained_targets(desired, can_trade, can_enter, initial=None):
    """Carry blocked positions. Exit disallowed names when possible, without redistributing.
    All arguments must correspond to the execution decision timestamp, not future daily bars.
    """
    for x in (can_trade, can_enter):
        if not x.index.equals(desired.index) or not x.columns.equals(desired.columns) or not x.dtypes.eq(bool).all():
            raise ValueError("Expected aligned boolean flags")
    if desired.isna().any().any() or not desired.index.is_monotonic_increasing:
        raise ValueError("Expected complete chronological targets")
    prev = pd.Series(0., index=desired.columns) if initial is None else initial
    if not prev.index.equals(desired.columns) or prev.isna().any():
        raise ValueError("Invalid opening holdings")
    positions = desired.where(can_enter, 0.).copy()
    for i in range(len(positions)):
        prev = positions.iloc[i].where(can_trade.iloc[i], prev)
        positions.iloc[i] = prev
    return positions
