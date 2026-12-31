"""Two staggered sleeves from causal targets. Never carry out-of-pool names intentionally."""

import numpy as np
from fe_memory.base import check


def smooth(target, previous, mask):
    lag = np.vstack((previous, target[:-1]))
    # Ineligible names are never deliberately carried. A side reduction is immediate.
    x = (target + np.where(mask, lag, 0.0)) * 0.5
    for side in (1, -1):
        budget = np.maximum(side * target, 0).sum(axis=1)
        gross = np.maximum(side * x, 0).sum(axis=1)
        ratio = np.minimum(1.0, budget / np.maximum(1e-15, gross))
        x = np.where(side * x > 0, x * ratio[:, None], x)
    return x


def overlay(engine, row, books):
    arm, t = row["arm"], row["period"]
    f = engine.folds[t]
    mask = engine.pack.p.mask.iloc[f["first"] : f["stop"]].fillna(False).to_numpy(dtype=bool)
    old, last = books.get((arm, f["fold"]), (engine.empty, None))

    def play(parts):
        target = engine.orders(t, parts, arm != "Buffer")
        prior = target[0] if last is None else last
        adjusted = smooth(target, prior, mask)
        return engine.play(t, adjusted, old), target[-1]

    parts = (
        list(zip(row["keys"].split("|"), map(float, row["weights"].split("|")), strict=True))
        if row["keys"]
        else []
    )
    fresh = [z for z in parts if z[0] in row["generation"].split("|")]
    check(len(parts) - len(fresh) == row["old"])
    y, tail = play(parts)
    net = float(y["net"].sum())
    keep = float(play([])[0]["net"].sum()) if parts else net
    lift = net - keep
    reuse = net - float(play(fresh)[0]["net"].sum()) if row["old"] else 0.0
    books[arm, f["fold"]] = (y["end"], tail)
    x = {
        k: row[k]
        for k in (
            "period",
            "i",
            "fold",
            "first",
            "stop",
            "maturity",
            "count",
            "old",
            "keys",
            "weights",
            "generation",
        )
    }
    x.update(
        arm=arm + "_X",
        net=net,
        stress=net - 5 * float(y["traded"].sum()),
        keep=keep,
        lift=lift,
        error=int(lift < -1e-7),
        loss=max(-lift, 0.0),
        reuse=reuse,
        reuse_error=int(reuse < -1e-7),
        reuse_loss=max(-reuse, 0.0),
    )
    return x, y
