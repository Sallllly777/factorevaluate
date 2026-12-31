"""Strict aligned rolling moments. Center before products to avoid large-offset cancellation."""

import numpy as np
import pandas as pd

from ..registry import Operator, ratio
from .arithmetic import multiply_units


def lookback(args):
    return args[2].value - 1


def covariance_units(x, y, _window):
    return multiply_units(x, y)


def centered_pairs(x, y, n, *, correlation):
    out = np.full(x.shape, np.nan)
    if len(x) >= n:
        left, right = (
            np.lib.stride_tricks.sliding_window_view(z.to_numpy(), n, axis=0) for z in (x, y)
        )
        step = max(1, 500000 // (x.shape[1] * n))
        for start in range(0, len(left), step):
            stop = min(start + step, len(left))
            a, b = left[start:stop], right[start:stop]
            # Translate first so a constant such as 0.1 has exactly zero centered norm.
            a = a - a[:, :, :1]
            b = b - b[:, :, :1]
            a -= a.mean(axis=-1, keepdims=True)
            b -= b.mean(axis=-1, keepdims=True)
            cross = np.einsum("ijk,ijk->ij", a, b)
            if correlation:
                scale = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
                values = np.clip(cross / np.where(scale > 0, scale, np.nan), -1.0, 1.0)
            else:
                values = cross / (n - 1)
            out[start + n - 1 : stop + n - 1] = values
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def corr(x, y, n):
    return centered_pairs(x, y, n, correlation=True)


def cov(x, y, n):
    return centered_pairs(x, y, n, correlation=False)


PAIR = ("panel", "panel", "pair_window")
OPS = (
    Operator(
        "ts_corr",
        1,
        PAIR,
        corr,
        ratio,
        lookback,
        scope="pairwise",
        missing="strict_paired_window",
        helpers=(centered_pairs,),
        rule="Pearson. Missing for constant input",
    ),
    Operator(
        "ts_covariance",
        1,
        PAIR,
        cov,
        covariance_units,
        lookback,
        scope="pairwise",
        missing="strict_paired_window",
        helpers=(centered_pairs, multiply_units),
        rule="Sample covariance ddof=1",
    ),
)
