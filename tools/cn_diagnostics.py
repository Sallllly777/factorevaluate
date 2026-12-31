"""Descriptive cross-sectional diagnostics, not a trading or portfolio simulator."""
import numpy as np
import pandas as pd


def common_mask(signals):
    mask = next(iter(signals.values())).notna()
    for value in signals.values():
        mask &= value.notna()
    return mask


def daily_rank_ic(signals, label):
    valid = common_mask(signals) & label.notna()
    enough = valid.sum(axis=1).ge(5)
    ranked = label.where(valid).rank(axis=1)
    series = {
        key: value.where(valid).rank(axis=1).corrwith(ranked, axis=1)
        for key, value in signals.items()
    }
    return pd.DataFrame(series).loc[enough].dropna(), int(valid.sum().sum())


def diagnostic(signals, label, cost_bp=5.0):
    """Form scores at t. Missing holding returns are disclosed and excluded within each leg."""
    ic, observations = daily_rank_ic(signals, label)
    if ic.empty:
        raise ValueError("No cross-section with at least five comparable returns")
    eligible = common_mask(signals)
    n = eligible.sum(axis=1)
    size = (n // 5).where(n >= 5)
    metrics = {}
    series = {}
    for key, value in signals.items():
        # Stable symbol order breaks ties at the portfolio boundary. No label enters membership.
        rank = value.where(eligible).rank(axis=1, method="first")
        upper = rank.gt(n - size, axis=0)
        lower = rank.le(size, axis=0)
        weights = (upper.astype(float) - lower.astype(float)).div(size, axis=0).fillna(0)
        changes = weights.diff().fillna(weights).abs().sum(axis=1)
        spread = 10000 * (label.where(upper).mean(axis=1) - label.where(lower).mean(axis=1))
        day = pd.DataFrame({"ic": ic[key], "spread_bp": spread, "traded": changes}).loc[ic.index].dropna()
        if day.empty:
            raise ValueError(f"No return spread for {key}")
        day["after_cost_bp"] = day.spread_bp - day.traded * cost_bp
        missing = (upper | lower) & label.isna()
        metrics[key] = {
            "rank_ic": float(ic[key].mean()),
            "positive_ic_fraction": float(ic[key].gt(0).mean()),
            "spread_days": len(day),
            "gross_bp": float(day.spread_bp.mean()),
            "traded_per_leg_capital": float(day.traded.mean()),
            "net_proxy_bp": float(day.after_cost_bp.mean()),
            "missing_leg_observations": int(missing.loc[ic.index].sum().sum()),
            "year_ic": {str(y): float(v) for y, v in ic[key].groupby(ic.index.year).mean().items()},
        }
        series[key] = day
    return {
        "common_observations": observations,
        "ic_days": len(ic),
        "first": str(ic.index[0].date()),
        "last": str(ic.index[-1].date()),
        "one_way_bp": cost_bp,
        "stats": metrics,
    }, pd.concat(series, axis=1)


def signal_diff(left, right):
    summary = {}
    for key, panel in left.items():
        other = right[key]
        assert panel.index.equals(other.index) and panel.columns.equals(other.columns)
        np.testing.assert_array_equal(panel.notna().values, other.notna().values)
        diff = (panel - other).abs()
        summary[key] = {
            "different_gt_1e-10": int(diff.gt(1e-10).sum().sum()),
            "max_abs": float(diff.max().max()),
        }
    return summary
