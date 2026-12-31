"""Convex blend of executed-policy targets. Shadow daily mark available at signal + 2."""

import numpy as np


def weights(diff, review):
    x = np.asarray(diff, float)
    r = np.asarray(review, float)
    if r.shape != (120,) or not np.isfinite(r).all():
        raise ValueError("Review history")
    sigma = max(1.0, float(r.std(ddof=1)))
    level = 0.25
    trace = []
    for i in range(len(x)):
        n = max(0, i - 1)
        settled = x[:n]
        if not np.isfinite(settled).all():
            raise ValueError("Missing settled observation")
        total = float(settled.sum())
        z = total / (sigma * np.sqrt(max(n, 1)))
        if level > 0:
            if z <= -1:
                level = 0.0
            elif z < 0:
                level = 0.25
            elif n >= 10 and z >= 1:
                level = 1.0
            elif n >= 5 and z >= 1:
                level = 0.5
        trace.append(dict(weight=level, settled=n, net_seen=total, z=float(z), sigma=sigma))
    return trace


def blend(base, child, w):
    if not base.index.equals(child.index) or not base.columns.equals(child.columns):
        raise ValueError("target axes")
    w = np.broadcast_to(np.asarray(w, dtype=float), (len(base),))
    if not ((0 <= w) & (w <= 1)).all():
        raise ValueError("invalid weight")
    return base.mul(1 - w, axis=0) + child.mul(w, axis=0)
