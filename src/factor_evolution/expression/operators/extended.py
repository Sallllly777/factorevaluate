"""Dimensionless transforms, strict trailing windows and eligible L1 scaling."""

import numpy as np
import pandas as pd

from ..registry import Operator, ratio
from .arithmetic import divide_units
from .pairwise import lookback as paired_lookback
from .temporal import lookback
from .transforms import flag


def signed_power(x, p):
    return np.sign(x) * np.power(np.abs(x), p)


def power(x, p):
    # NumPy defines NaN**0 and 1**NaN as 1. Neither observation is complete.
    base = x.to_numpy(dtype=float)
    exponent = np.asarray(p, dtype=float)
    valid = np.isfinite(base) & np.isfinite(exponent) & ~((base == 0) & (exponent <= 0))
    values = np.power(base, exponent, out=np.full(x.shape, np.nan), where=valid)
    return pd.DataFrame(values, index=x.index, columns=x.columns)


def _windows(n, *frames):
    """Yield output positions and read-only (end day, symbol, lag) blocks."""
    if len(frames[0]) < n:
        return
    views = [
        np.lib.stride_tricks.sliding_window_view(f.to_numpy(dtype=float), n, axis=0) for f in frames
    ]
    step = max(1, 500_000 // (n * frames[0].shape[1]))
    for start in range(0, len(views[0]), step):
        stop = min(start + step, len(views[0]))
        yield slice(start + n - 1, stop + n - 1), tuple(v[start:stop] for v in views)


def _age(x, n, arg):
    out = np.full(x.shape, np.nan)
    for pos, (a,) in _windows(n, x):
        recent = arg(a[..., ::-1], axis=-1)
        out[pos] = np.where(np.isfinite(a).all(axis=-1), recent, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def age_max(x, n):
    return _age(x, n, np.argmax)


def age_min(x, n):
    return _age(x, n, np.argmin)


def quantile(x, n, q):
    return x.rolling(n, min_periods=n).quantile(q, interpolation="linear")


def product(x, n):
    out = np.full(x.shape, np.nan)
    for pos, (a,) in _windows(n, x):
        out[pos] = np.prod(a, axis=-1)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _center(a):
    # Binary scaling keeps tiny/huge values out of the under/overflow range
    # of the normal equations. Translate before taking the mean for large offsets.
    exponent = np.frexp(np.max(np.abs(a), axis=-1))[1]
    shifted = np.ldexp(a, -exponent[..., None])
    shifted -= shifted[..., :1].copy()
    shifted -= shifted.mean(axis=-1, keepdims=True)
    return shifted, exponent


def _ols(y, x, n, *, residual):
    out = np.full(y.shape, np.nan)
    for pos, (a, b) in _windows(n, y, x):
        dy, ey = _center(a)
        dx, ex = _center(b)
        norm = np.einsum("ijk,ijk->ij", dx, dx)
        cross = np.einsum("ijk,ijk->ij", dx, dy)
        beta = cross / np.where(norm > 0, norm, np.nan)
        if residual:
            out[pos] = np.ldexp(dy[..., -1] - beta * dx[..., -1], ey)
        else:
            out[pos] = np.ldexp(beta, ey - ex)
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def slope(y, x, n):
    return _ols(y, x, n, residual=False)


def resid(y, x, n):
    return _ols(y, x, n, residual=True)


def slope_units(y, x, _window):
    return divide_units(y, x)


def scale(x):
    # Scale first, so two finite values near float64 max still have valid weights.
    largest = x.abs().max(axis=1)
    scaled = x.div(largest.where(largest.gt(0)), axis=0)
    return scaled.div(scaled.abs().sum(axis=1, min_count=1), axis=0)


def or3(left, right):
    yes = left.eq(1) | right.eq(1)
    no = left.eq(0) & right.eq(0)
    return yes.astype(float).where(yes | no)


WINDOW = ("panel", "window")
OLS = ("panel", "panel", "ols_window")
OPS = (
    Operator(
        "signed_power",
        1,
        ("ratio_panel", "positive"),
        signed_power,
        ratio,
        rule="Sign of x times abs(x) raised to positive p",
    ),
    Operator(
        "power",
        1,
        ("ratio_panel", "ratio_number"),
        power,
        ratio,
        rule="Real powers only. Missing for zero base with nonpositive exponent",
    ),
    Operator(
        "ts_arg_max",
        1,
        WINDOW,
        age_max,
        ratio,
        lookback,
        missing="strict_window",
        rule="Sessions since most recent maximum. Today is zero",
    ),
    Operator(
        "ts_arg_min",
        1,
        WINDOW,
        age_min,
        ratio,
        lookback,
        missing="strict_window",
        rule="Sessions since most recent minimum. Today is zero",
    ),
    Operator(
        "ts_quantile",
        1,
        ("panel", "window", "probability"),
        quantile,
        history=lookback,
        missing="strict_window",
        rule="Sample quantile with linear interpolation at q in [0,1]",
    ),
    Operator(
        "ts_product",
        1,
        ("ratio_panel", "window"),
        product,
        ratio,
        lookback,
        missing="strict_window",
        rule="Product of d ratios. Nonfinite output becomes missing",
    ),
    Operator(
        "ts_ols_slope",
        1,
        OLS,
        slope,
        slope_units,
        paired_lookback,
        scope="pairwise",
        missing="strict_paired_window",
        rule="Slope of y on x with intercept. Missing for constant x",
    ),
    Operator(
        "ts_ols_resid",
        1,
        OLS,
        resid,
        history=paired_lookback,
        scope="pairwise",
        missing="strict_paired_window",
        rule="Last residual of y on x with intercept. Missing for constant x",
    ),
    Operator(
        "cs_scale",
        1,
        ("panel",),
        scale,
        ratio,
        scope="cross_section",
        missing="exclude",
        rule="Normalize by eligible cross-sectional L1 norm. Missing for zero norm",
    ),
    Operator(
        "or3",
        1,
        ("predicate", "predicate"),
        or3,
        flag,
        missing="three_valued",
        rule="True dominates unknown. False requires two false inputs",
    ),
)
