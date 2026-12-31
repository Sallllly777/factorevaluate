"""Finite exponential windows and absolute calendar coordinates."""

import numpy as np
import pandas as pd

from ..registry import Operator, ratio
from .temporal import lookback


def exponential(x, d, factor):
    out = np.full(x.shape, np.nan)
    if len(x) >= d:
        w = np.power(float(factor), np.arange(d - 1, -1, -1))
        values = np.lib.stride_tricks.sliding_window_view(x.to_numpy(dtype=float), d, axis=0)
        out[d - 1 :] = np.einsum("ijk,k->ij", values, w) / w.sum()
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def step(x, *, calendar):
    if not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("Invalid global calendar")
    positions = calendar.get_indexer(x.index)
    if (positions < 0).any():
        raise ValueError("Missing global session")
    values = np.broadcast_to(positions[:, None] + 1, x.shape)
    return pd.DataFrame(values, index=x.index, columns=x.columns).where(x.notna())


EXP = Operator(
    "ts_decay_exp",
    1,
    ("panel", "window", "unit_interval"),
    exponential,
    history=lookback,
    missing="strict_window",
    rule="Finite normalized factor**lag, 0 < factor <= 1",
)
STEP = Operator(
    "ts_step",
    1,
    ("panel",),
    step,
    ratio,
    scope="calendar",
    rule="Global 1-based trading session ordinal, masked by the input",
)
