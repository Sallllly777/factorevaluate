"""Trade-date fee reconciliation on executed signed notional, per side of fixed capital."""

from decimal import Decimal

import numpy as np
import pandas as pd

from .base import CFG, check


def split_flows(pos, daily, market):
    check(pos.index.equals(daily.index) and pos.columns.equals(market.names), "axes")
    old = np.zeros(len(market.names))
    buy, sell = [], []
    for i, (after, t) in enumerate(zip(pos.to_numpy(), daily.entry, strict=True)):
        d = market.days.get_loc(t)
        check(daily.valuation.iloc[i] == market.days[d + 1])
        if i:
            check(t == daily.valuation.iloc[i - 1], "flow gap")
        flow = after - old
        buy.append(np.maximum(flow, 0).sum())
        sell.append(np.maximum(-flow, 0).sum())
        old = after * market.growth[d + 1]
        for src, dst, rate in market.exchanges.get(d + 1, []):
            old[dst] += after[src] * rate
            old[src] = 0.0
    check(np.allclose(np.add(buy, sell), daily.traded, atol=1e-11, rtol=0), "Trade ledger mismatch")
    return np.asarray(buy), np.asarray(sell)


def reprice(pos, daily, market):
    x = daily.copy()
    check(
        x.entry.min() >= pd.Timestamp("2024-01-01") and x.entry.max() < pd.Timestamp("2026-01-01"),
        "Not covered by historical schedule",
    )
    x["buy"], x["sell"] = split_flows(pos, x, market)
    fees = CFG["fees_bp"]
    for code, rate in fees.items():
        x[code + "_bp"] = rate * (x.sell if code == "stamp_sell" else x.traded)
    x["public_bp"] = sum(x[k + "_bp"] for k in fees)
    x["after_public_bp"] = x.gross_bp - x.public_bp
    x["legacy_cost_bp"] = 5 * x.traded
    x["stress_net_bp"] = x.gross_bp - 10 * x.traded
    check(np.allclose(x.gross_bp - x.legacy_cost_bp, x.net_bp, rtol=0, atol=1e-10))
    return x


def reconcile_model(charged_ids, invoices):
    """Only settled CNY line items. Missing or unmatched calls are never priced at zero."""
    seen = set()
    total = Decimal("0")
    for x in invoices:
        check(x["request_id"] not in seen and x["bill_ref"] and x["model"] and x["provider"])
        check(x["currency"] == "CNY" and x["status"] == "settled" and x["billed_at"])
        seen.add(x["request_id"])
        value = Decimal(str(x["paid_cny"]))
        check(value.is_finite() and value >= 0)
        total += value
    check(seen == set(charged_ids) and len(seen) == len(charged_ids), "Unreconciled model calls")
    return str(total)
