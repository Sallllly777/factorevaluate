"""Retrospective event audit only. Never pass this ledger to the signal engine."""
from decimal import Decimal
from numbers import Integral

import pandas as pd


def check_exits(bars, events, end):
    last = bars.reset_index().groupby("symbol").date.max()
    early = set(last[last < end].index)
    named = {e["symbol"] for e in events}
    if len(named) != len(events) or not named.issubset(early):
        raise ValueError("Exit ledger and archive disagree")
    audit = []
    for event in events:
        sym = event["symbol"]
        rows = bars.loc[sym]
        live = rows.trading.eq(1) & rows.volume.gt(0)
        active = rows[live]
        if (active.index[-1] != pd.Timestamp(event["last_active"])
                or rows.index[-1] != pd.Timestamp(event["last_bar"])
                or not active.index[-1] < pd.Timestamp(event["delist"]) <= end):
            raise ValueError("Event date mismatch for " + sym)
        prior = float(active.close.iloc[-1])
        row = dict(event, last_close=prior, halted_rows=int((rows.index > active.index[-1]).sum()),
                   source=["https://static.cninfo.com.cn/finalpage/" + s + ".PDF" for s in event["source"]])
        if event["type"] == "exchange":
            dt = pd.Timestamp(event["listed"])
            target = bars.loc[(event["into"], dt)]
            if dt < pd.Timestamp(event["delist"]) or not (target.trading == 1 and target.volume > 0):
                raise ValueError("No verified successor bar")
            row["successor_open"] = float(target.open)
            value = float(target.open) * event["ratio"]
        elif event["type"] == "cash_option":
            value = event["conditional_cash"]
        else:
            raise ValueError("Unknown event")
        row.update(conditional_value=value, conditional_change=value/prior-1)
        audit.append(row)
    return audit, sorted(early - named)


def _day(value):
    day = pd.Timestamp(value)
    if pd.isna(day) or day.tzinfo is not None or day != day.normalize():
        raise ValueError("Expected an exchange-local calendar day")
    return day


def _quantity(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Expected a non-negative whole number of shares")
    return int(value)


def _positive(value):
    x = Decimal(str(value))
    if not x.is_finite() or x <= 0:
        raise ValueError("Expected a positive event rate")
    return x


def settle_exit(event, shares, as_of, *, accepted_shares=None, credited_on=None,
                allocated_shares=None):
    """Reconcile one long position at day-end. Do not use for signal selection.

    shares is the holder's *entire* record-date position. Supply accepted_shares
    only for confirmed, valid elections. credited_on is an account-level input
    or an explicit scenario assumption. Registration and listing do not prove
    account credit. The output is a snapshot, never a series of additive flows.
    unresolved_shares counts original units with no usable settlement, not a
    second asset to add to NAV. Cash is gross. No market sale is assumed.
    """
    qty = _quantity(shares)
    if not qty:
        raise ValueError("Expected a positive record-date position")
    day = _day(as_of)
    out = dict(symbol=event["symbol"], input_shares=qty, status="unresolved",
               unresolved_shares=qty, cash_available=0.0, successor=None,
               shares_available=0, theoretical_shares=None, fraction_pending=False)
    kind = event.get("type")
    if not event.get("record_date") or kind not in {"cash_option", "cash", "exchange"}:
        return out
    record = _day(event["record_date"])
    if day < record:
        return dict(out, status="before_record")
    credit = None if credited_on is None else _day(credited_on)
    if credit is not None and credit < record:
        raise ValueError("Account credit precedes record date")
    credited = credit is not None and day >= credit

    if kind in {"cash_option", "cash"}:
        if allocated_shares is not None:
            raise ValueError("Unexpected share allocation for cash")
        if kind == "cash_option":
            results = _day(event.get("results_announced", record))
            transfer = _day(event.get("transfer_announced", results))
            if not record <= results <= transfer:
                raise ValueError("Invalid cash election timeline")
            if day < results or accepted_shares is None:
                return dict(out, status="pending_election")
            accepted = _quantity(accepted_shares)
            if accepted > qty:
                raise ValueError("Election exceeds position")
            if not accepted:
                return dict(out, status="unexercised")
            if day < transfer:
                return dict(out, status="pending_transfer")
            price = event.get("conditional_cash")
        else:
            if accepted_shares is not None:
                raise ValueError("Unexpected election for mandatory cash")
            accepted, price = qty, event.get("cash_per_share")
        if price is None:
            return out
        if not credited:
            return dict(out, status="pending_credit")
        return dict(out, status="settled" if accepted == qty else "partial_cash",
                    cash_available=float(accepted * _positive(price)),
                    unresolved_shares=qty-accepted)

    if accepted_shares is not None:
        raise ValueError("Unexpected election for mandatory share exchange")
    if not event.get("into") or event.get("ratio") is None:
        return out
    total = qty * _positive(event["ratio"])
    whole = int(total)
    fractional = total != whole
    out.update(successor=event["into"], theoretical_shares=float(total),
               fraction_pending=fractional)
    if not credited:
        return dict(out, status="pending_credit")
    if not event.get("listed") or day < _day(event["listed"]):
        return dict(out, status="pending_listing")
    if allocated_shares is not None:
        allocated = _quantity(allocated_shares)
        if allocated not in (whole, whole + int(fractional)):
            raise ValueError("Allocation inconsistent with the announced share ratio")
        out["fraction_pending"] = False
    elif fractional and event.get("allocation_rule") != "largest_remainder_random_ties":
        return dict(out, status="unknown_allocation_rule")
    else:
        # A tail lottery may add one extra share. Release only the known minimum.
        allocated = whole
    return dict(out, status="pending_fraction" if out["fraction_pending"] else "settled",
                unresolved_shares=0, shares_available=allocated)
