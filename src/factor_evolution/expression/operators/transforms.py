"""Pointwise primitives. Keep index alignment and propagate missing data."""

import numpy as np

from ..registry import Operator, ratio, same


def absolute(x):
    return np.abs(x)


def sign(x):
    return np.sign(x)


def log(x):
    return np.log(x.where(x > 0))


def larger(x, y):
    return np.maximum(x, y)


def smaller(x, y):
    return np.minimum(x, y)


def missing(x):
    return x.isna().astype(float)


def flag(*units):
    return None


PAIR = ("number", "number")
OPS = (
    Operator("abs", 1, ("panel",), absolute),
    Operator("sign", 1, ("panel",), sign, ratio),
    Operator(
        "log", 1, ("ratio_panel",), log, ratio, rule="Natural log. Nonpositive values become missing"
    ),
    Operator("maximum", 1, PAIR, larger, same),
    Operator("minimum", 1, PAIR, smaller, same),
    Operator("is_nan", 1, ("panel",), missing, flag, missing="observe_active_only"),
)
