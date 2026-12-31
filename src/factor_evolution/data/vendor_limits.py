"""Reconcile RQAlpha native, unadjusted daily bands against the BaoStock opening screen."""

import numpy as np

from .limits import _cents


def combine_limits(bars, rules, quotes):
    """Retain the original decision for unverified regimes. Fail closed on any conflict.

    A missing pair or two zeros cannot by themselves prove an unrestricted session.
    A missing vendor row may use an estimated rule only when that rule was supported.
    """
    if (
        not bars.index.equals(rules.index)
        or not quotes.index.is_unique
        or quotes.index.names != ["symbol", "date"]
        or not bars.index.is_unique
    ):
        raise ValueError("Inconsistent limit inputs")
    x = quotes.reindex(bars.index)
    op, ref = _cents(bars.open), _cents(bars.preclose)
    hi, lo = _cents(x.limit_up), _cents(x.limit_down)
    match = (op > 0) & (ref > 0) & (op == _cents(x.open)) & (ref == _cents(x.prev_close))
    good = match & (lo > 0) & (lo < hi) & (lo <= op) & (op <= hi)
    same = (_cents(rules.upper) == hi) & (_cents(rules.lower) == lo)
    regular = rules.estimated.to_numpy()
    eligible = regular | rules.reason.isin(["history_unverified", "resumption"]).to_numpy()
    present = bars.index.isin(quotes.index)
    use = eligible & good & (~regular | same)
    fallback = regular & ~present
    double_zero = x.limit_up.eq(0).to_numpy() & x.limit_down.eq(0).to_numpy()
    source = np.select(
        [
            rules.suspended,
            use & regular,
            use,
            fallback,
            eligible & double_zero & match & ~regular,
            eligible & present,
        ],
        ["suspended", "confirmed", "supplement", "rule_only", "zero_pair", "conflict"],
        default="unknown",
    )
    out = rules.copy()
    out["source"] = source
    out["vendor_present"] = present
    out["quote_match"] = match
    out["upper"] = np.where(use, hi / 100, rules.upper.where(fallback))
    out["lower"] = np.where(use, lo / 100, rules.lower.where(fallback))
    out["estimated"] = fallback
    out["unknown"] = ~(use | fallback | out.suspended.to_numpy())
    out["at_upper"] = (use & (op == hi)) | (fallback & rules.at_upper)
    out["at_lower"] = (use & (op == lo)) | (fallback & rules.at_lower)
    out["buy_allowed"] = (use | fallback) & ~out.at_upper
    out["sell_allowed"] = (use | fallback) & ~out.at_lower
    out["reason"] = np.where(use, "vendor_limit", np.where(eligible, source, rules.reason))
    out["rate"] = rules.rate.where(fallback)
    return out
