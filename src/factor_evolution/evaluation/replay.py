"""Open-to-open signed factor spread in units of fixed capital per side.

There is no borrow model. Retain blocked positions, mark before rebalance, and
do not redistribute an unfilled order to increase another order. Costs debit
a separate P&L account. Targets are idealized fractional opening notionals.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.exits import settle_exit


@dataclass(frozen=True)
class Market:
    days: pd.DatetimeIndex
    names: pd.Index
    growth: np.ndarray
    st: np.ndarray
    active: np.ndarray
    exchanges: dict
    records: dict


def prepare_market(bars, days, names, exits):
    def matrix(series):
        return series.unstack("symbol").reindex(index=days, columns=names)

    raw = matrix(bars.open)
    active = matrix(bars.trading).eq(1) & raw.gt(0)
    # At a halted/missing open, carry the prior known close, never a future exit quote.
    close = matrix(bars.close * bars.adj_factor).ffill()
    mark = matrix(bars.open * bars.adj_factor).where(active, close.shift())
    growth = mark.div(mark.shift()).fillna(1).to_numpy()
    if not np.isfinite(growth).all() or (growth <= 0).any():
        raise ValueError("Invalid price basis")
    exchanges, records = {}, {}
    for event in exits:
        i = names.get_loc(event["symbol"])
        record = days.get_loc(pd.Timestamp(event["record_date"]))
        records.setdefault(record, []).append((i, event["type"]))
        if event["type"] == "cash_option":
            # No evidence of exercise. Do not automatically credit the conditional cash price.
            continue
        if event["type"] != "exchange":
            raise ValueError("Unsupported historical event")
        d = days.get_loc(pd.Timestamp(event["listed"]))
        j = names.get_loc(event["into"])
        last = days.get_loc(pd.Timestamp(event["last_active"]))
        if (
            not last < record < d
            or active.iloc[last + 1 : d + 1, i].any()
            or not active.iat[d, j]
            or i == j
        ):
            raise ValueError("Invalid conversion dates or missing successor opening")
        # A reference lot gives the published ratio for a fractional-notional scenario.
        # Actual credit and fractional allocation are unknown. Never add the amount twice.
        result = settle_exit(event, 10000, days[d], credited_on=days[d])
        if result["status"] != "settled" or result["successor"] != names[j]:
            raise ValueError("Cannot model exchange using the reference lot")
        ratio = result["shares_available"] / 10000
        last_raw = bars.loc[(names[i], days[last]), "close"]
        multiple = ratio * raw.iat[d, j] / last_raw
        exchanges.setdefault(d, []).append((i, j, multiple))
    return Market(
        days, names, growth, matrix(bars.is_st).eq(1).to_numpy(), active.to_numpy(), exchanges, records
    )


def permissions(market, band=None):
    if band is None:
        return market.active, market.active

    def allow(field):
        flag = band[field].unstack("symbol").reindex(index=market.days, columns=market.names)
        return flag.eq(True).to_numpy() & market.active

    return allow("buy_allowed"), allow("sell_allowed")


def rebalance(old, target, buy, sell):
    change = target - old
    blocked_up = (change > 1e-12) & ~buy
    blocked_down = (change < -1e-12) & ~sell
    desired = np.where(np.where(change > 0, buy, sell), target, old)
    # Reduce positions first. Preserve frozen inventory even if price drift breaches
    # a side budget. Only scale down additions on the same side, never force a fill.
    kept = np.where(old * desired > 0, np.sign(old) * np.minimum(abs(old), abs(desired)), 0.0)
    add = desired - kept
    for sign in (1, -1):
        free = max(0.0, 1.0 - np.maximum(sign * kept, 0.0).sum())
        mask = sign * add > 0
        requested = (sign * add[mask]).sum()
        if requested > free:
            add[mask] *= free / requested
    return kept + add, blocked_up, blocked_down


def replay(
    target,
    sizes,
    market,
    permits,
    start,
    *,
    exchange=True,
    cost_bp=5.0,
    trace=False,
    positions=None,
    stop=None,
):
    """Signal t, trade t+1, value t+2. No liquidation fee at the sample boundary."""
    for panel in (target, sizes):
        if not panel.index.equals(market.days) or not panel.columns.equals(market.names):
            raise ValueError("Misaligned replay input")
    if cost_bp < 0 or not 0 <= start < len(market.days) - 2:
        raise ValueError("Invalid fee or first signal")
    orders, size = target.to_numpy(), sizes.to_numpy()
    if not np.isfinite(orders).all():
        raise ValueError("Missing target")
    buy, sell = permits
    if any(x.shape != orders.shape or x.dtype != bool for x in permits):
        raise ValueError("Invalid trading flags")
    before = np.zeros(len(market.names))
    rows, ledger, failures = [], [], []
    dates, names = market.days, market.names
    stop = len(dates) - 2 if stop is None else stop
    if not start < stop <= len(dates) - 2:
        raise ValueError("Invalid replay boundary")
    for t in range(start, stop):
        d = t + 1
        goal = np.where(market.st[d], 0.0, orders[t])
        after, blocked_up, blocked_down = rebalance(before, goal, buy[d], sell[d])
        flow = after - before
        if positions is not None:
            positions.append(after.copy())
        if ((flow > 1e-12) & ~buy[d]).any() or ((flow < -1e-12) & ~sell[d]).any():
            raise AssertionError("Disallowed execution")
        if trace:
            for i in np.flatnonzero(blocked_up | blocked_down):
                failures.append(
                    {
                        "signal": dates[t],
                        "opening": dates[d],
                        "symbol": names[i],
                        "prior": before[i],
                        "target": goal[i],
                        "held": after[i],
                        "direction": "buy" if blocked_up[i] else "sell",
                    }
                )
        for i, kind in market.records.get(d, []):
            ledger.append(
                {
                    "day": str(dates[d].date()),
                    "event": "record",
                    "kind": kind,
                    "symbol": names[i],
                    "weight": float(after[i]),
                }
            )
        if not np.isfinite(size[t, after != 0]).all():
            raise ValueError("No historical cap for held stock")
        following = after * market.growth[d + 1]
        conversion_bp = 0.0
        if exchange:
            for i, j, multiple in market.exchanges.get(d + 1, []):
                incoming = after[i] * multiple
                jump = incoming - following[i]
                following[j] += incoming
                following[i] = 0.0
                conversion_bp += jump * 1e4
                ledger.append(
                    {
                        "day": str(dates[d + 1].date()),
                        "event": "assumed_exchange",
                        "symbol": names[i],
                        "successor": names[j],
                        "weight": float(after[i]),
                        "received": float(incoming),
                        "change_bp": float(jump * 1e4),
                    }
                )
        gross = (following - after).sum() * 1e4
        traded = abs(flow).sum()
        rows.append(
            (
                dates[t],
                dates[d],
                dates[d + 1],
                gross,
                traded,
                gross - cost_bp * traded,
                int(blocked_up.sum()),
                int(blocked_down.sum()),
                abs(goal - after).sum(),
                np.maximum(after, 0).sum(),
                np.maximum(-after, 0).sum(),
                np.nansum(after * size[t]),
                conversion_bp,
            )
        )
        before = following
    daily = pd.DataFrame(
        rows,
        columns=[
            "signal",
            "entry",
            "valuation",
            "gross_bp",
            "traded",
            "net_bp",
            "blocked_buy",
            "blocked_sell",
            "gap_l1",
            "long",
            "short",
            "size_z",
            "conversion_bp",
        ],
    ).set_index("signal")
    return daily, ledger, failures
