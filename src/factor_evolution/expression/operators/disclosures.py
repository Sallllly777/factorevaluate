"""Explicit as-of observations, and within-security vectors. Never impute raw prices."""

import numpy as np

from ..registry import UNITS, Operator, ratio


def money(*units):
    return UNITS["money"]


def pit_value(observations, days):
    # Data are (value, calendar age since publication), selected by the as-of ledger.
    def read(x):
        if isinstance(x, tuple) and len(x) == 2 and 0 <= x[1] <= days:
            return x[0]
        return np.nan

    return observations.map(read)


def aggregate(panel, stat):
    def compute(x):
        if not isinstance(x, tuple):
            return np.nan
        a = np.array(x, dtype=float)
        v = a[np.isfinite(a)]
        if stat == "count":
            return float(len(v)) if len(v) or not x else np.nan
        if not len(v):
            return np.nan
        return float(
            {"sum": np.sum, "avg": np.mean, "max": np.max, "min": np.min, "std": np.std}[stat](v)
        )

    return panel.map(compute)


def average(x):
    return aggregate(x, "avg")


def total(x):
    return aggregate(x, "sum")


def count(x):
    return aggregate(x, "count")


def high(x):
    return aggregate(x, "max")


def low(x):
    return aggregate(x, "min")


def std(x):
    return aggregate(x, "std")


OPS = (
    Operator(
        "pit_value",
        1,
        ("pit_money", "window"),
        pit_value,
        money,
        missing="no_future_or_stale",
        rule="CNY observation up to explicit publication age in calendar days",
    ),
    *(
        Operator(
            name, 1, ("vector",), fn, ratio, missing="finite_elements_no_coverage_missing", rule=rule
        )
        for name, fn, rule in (
            ("vec_avg", average, "Mean of observed ratios"),
            ("vec_sum", total, "Sum of observed ratios"),
            ("vec_count", count, "Valid element count. Known empty vector counts as zero"),
            ("vec_min", low, "Minimum observed ratio"),
            ("vec_max", high, "Maximum observed ratio"),
            ("vec_std_dev", std, "Population standard deviation of observed ratios"),
        )
    ),
)
