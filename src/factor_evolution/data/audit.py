"""Compare raw daily provider observations without using either as ground truth."""

import numpy as np

from .feeds import OHLC
from .schema import validate


def compare(left, right):
    _, a, ma = validate(left)
    _, b, mb = validate(right)
    if ma["market"] != mb["market"] or ma["basis"] != mb["basis"]:
        raise ValueError("Use the same market and price adjustment")
    a = a.dropna(subset=["close"])
    b = b.dropna(subset=["close"])
    common = a.index.intersection(b.index)
    if not len(common):
        raise ValueError("No matching active bars")
    report = {
        "left": ma["source"],
        "right": mb["source"],
        "overlap": len(common),
        "left_only": len(a) - len(common),
        "right_only": len(b) - len(common),
        "fields": {},
    }
    for key in OHLC + ["volume", "amount"]:
        if key not in a or key not in b:
            continue
        diff = (a.loc[common, key] - b.loc[common, key]).abs().dropna()
        if not len(diff):
            continue
        # Allow floating point unit-conversion noise only.
        largest = diff.idxmax()
        eps = 1e-5 if key in ("volume", "amount") else 1e-9
        report["fields"][key] = {
            "n": len(diff),
            "equal": int((diff <= eps).sum()),
            "tolerance": eps,
            "median_abs": float(diff.median()),
            "p99_abs": float(np.percentile(diff, 99)),
            "max_abs": float(diff.max()),
            "max_at": [largest[0], str(largest[1].date())],
        }
    return report
