"""Strict trailing windows and eligible cross-sections."""

import numpy as np
import pandas as pd

from ..registry import Operator, ratio
from .temporal import lookback, mean, std


def low(x, n):
    return x.rolling(n, min_periods=n).min()


def high(x, n):
    return x.rolling(n, min_periods=n).max()


def decay(x, n):
    # Each slice ends at the signal date. A gap contaminates the entire window.
    out = np.full(x.shape, np.nan)
    if len(x) >= n:
        windows = np.lib.stride_tricks.sliding_window_view(x.to_numpy(), n, axis=0)
        weights = np.arange(1, n + 1, dtype=float)
        out[n - 1 :] = np.einsum("ijk,k->ij", windows, weights) / weights.sum()
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def rolling_z(x, n):
    sigma = std(x, n)
    return (x - mean(x, n)) / sigma.where(sigma.gt(0) & high(x, n).ne(low(x, n)))


def moments(x):
    mu = x.mean(axis=1)
    sigma = x.std(axis=1, ddof=0)
    constant = x.max(axis=1).eq(x.min(axis=1))
    return mu, sigma.mask(constant, 0.0)


def zscore(x):
    mu, sigma = moments(x)
    return x.sub(mu, axis=0).div(sigma.where(sigma.gt(0)), axis=0)


def winsorize(x, k):
    mu, sigma = moments(x)
    return x.clip(lower=mu - k * sigma, upper=mu + k * sigma, axis=0).where(sigma.gt(0), x, axis=0)


WINDOW = ("panel", "window")
OPS = (
    Operator("ts_min", 1, WINDOW, low, history=lookback, missing="strict_window"),
    Operator("ts_max", 1, WINDOW, high, history=lookback, missing="strict_window"),
    Operator(
        "ts_decay_linear",
        1,
        WINDOW,
        decay,
        history=lookback,
        missing="strict_window",
        rule="Oldest weight 1 through newest d, normalized by d(d+1)/2",
    ),
    Operator(
        "ts_zscore",
        1,
        ("panel", "pair_window"),
        rolling_z,
        ratio,
        lookback,
        missing="strict_window",
        helpers=(mean, std, high, low),
        rule="Sample standard deviation. Missing for zero dispersion",
    ),
    Operator(
        "cs_zscore",
        1,
        ("panel",),
        zscore,
        ratio,
        scope="cross_section",
        missing="exclude",
        helpers=(moments,),
        rule="Population standard deviation. Missing for zero dispersion",
    ),
    Operator(
        "cs_winsorize",
        1,
        ("panel", "positive"),
        winsorize,
        scope="cross_section",
        missing="exclude",
        helpers=(moments,),
        rule="Clip at mean plus/minus k population standard deviations",
    ),
)
