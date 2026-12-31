import operator

import numpy as np
import pandas as pd

from ..registry import Operator, same


def multiply_units(a, b):
    return (a[0] + b[0], a[1] + b[1])


def divide_units(a, b):
    return (a[0] - b[0], a[1] - b[1])


def safe_div(x, y):
    if isinstance(y, pd.DataFrame):
        return x / y.where(y != 0)
    return x / y if y != 0 else x * np.nan


def predicate(left, right):
    same(left, right)
    return None  # noqa: RET501,PLR1711 - None is the predicate dimension in this contract.


def greater(x, y):
    result = x > y
    return result.astype(float).where(pd.notna(x) & pd.notna(y))


def choose(mask, yes, no):
    return pd.DataFrame(np.where(mask.eq(1), yes, no), index=mask.index, columns=mask.columns).where(
        mask.notna()
    )


def choice_units(mask, yes, no):
    return same(yes, no)


PAIR = ("number", "number")
OPS = (
    Operator("add", 1, PAIR, operator.add, same),
    Operator("sub", 1, PAIR, operator.sub, same),
    Operator("mul", 1, PAIR, operator.mul, multiply_units),
    Operator("safe_div", 1, PAIR, safe_div, divide_units),
    Operator("neg", 1, ("panel",), operator.neg),
    Operator("gt", 1, PAIR, greater, predicate),
    Operator("where", 1, ("predicate", "number", "number"), choose, choice_units),
)
