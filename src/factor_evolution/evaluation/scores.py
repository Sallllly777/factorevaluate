"""All inputs here must be observable by the signal close."""

import numpy as np
import pandas as pd


def size_controls(signals, cap):
    """Regress each score on an intercept and log estimated circulating market cap per day."""
    first = next(iter(signals.values()))
    if not first.index.equals(cap.index) or not first.columns.equals(cap.columns):
        raise ValueError("Signal and market capitalization axes differ")
    eligible = pd.DataFrame(True, index=cap.index, columns=cap.columns)
    for panel in signals.values():
        if not panel.index.equals(cap.index) or not panel.columns.equals(cap.columns):
            raise ValueError("Signal alignment")
        eligible &= np.isfinite(panel)
    if (eligible & (~np.isfinite(cap) | cap.le(0))).values.any():
        raise ValueError("No size estimate on the common sample")
    x = np.log(cap.where(cap.gt(0)))
    sample = x.where(eligible)
    mu, sigma = sample.mean(axis=1), sample.std(axis=1, ddof=0)
    if (eligible.any(axis=1) & ~sigma.gt(0)).any():
        raise ValueError("Degenerate size cross-section")
    # Stale caps only for reporting already-held, suspended names. Never for selection.
    exposure = x.ffill().sub(mu, axis=0).div(sigma, axis=0)
    z = exposure.where(eligible)
    residual = {}
    for key, panel in signals.items():
        y = panel.where(eligible)
        centered = y.sub(y.mean(axis=1), axis=0)
        beta = (z * centered).sum(axis=1) / z.pow(2).sum(axis=1).where(eligible.any(axis=1))
        residual[key] = centered - z.mul(beta, axis=0)
    return eligible, exposure, residual


def quintile_target(score, eligible):
    """Replicate the original stable symbol tie-break. No label or open status enters."""
    n = eligible.sum(axis=1)
    k = (n // 5).where(n >= 5)
    r = score.where(eligible).rank(axis=1, method="first")
    long = r.gt(n - k, axis=0)
    short = r.le(k, axis=0)
    return (long.astype(float) - short.astype(float)).div(k, axis=0).fillna(0)
