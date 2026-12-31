"""Rolling, cluster-balanced conditional gain and loss estimates, in 25% sleeve bp."""

from collections import Counter

import numpy as np
from archive_d4 import POOLS, check, groups


def training(rows, r, pool, expand):
    selected = []
    for u in rows:
        if u["i"] >= r["i"] or u["maturity"] >= r["first"]:
            continue
        keys = u["items"] if expand else u["paths"][POOLS[pool]]
        obs = [u["items"][k] for k in keys]
        ids = [z["cluster"] for z in obs] if expand else groups(obs)
        counts = Counter(ids)
        for z, h in zip(obs, ids, strict=True):
            selected.append((z, u["maturity"], 1 / counts[h]))
    return selected


def numeric(x):
    return [x[k] for k in "depth train review direct recent vol risk turn shift coverage".split()]


def forecast(hist, items, first):
    last = max((d for _, d, _ in hist), default=-1)
    check(last < first)
    meta = dict(n=len(hist), last=last, groups=round(sum(w for _, _, w in hist)))
    if not hist:
        return [
            dict(
                **meta,
                p=0.5,
                win=0.0,
                loss=0.0,
                net=0.0,
                fee=0.0,
                gross=0.0,
                effective=0.0,
                frequency=0.5,
                mean=0.0,
            )
            for _ in items
        ]
    data = [z for z, _, _ in hist]
    x = np.array(list(map(numeric, data)))
    sd = x.std(axis=0)
    y = np.array([z["y"] for z in data])
    cost = np.array([z["cost"] for z in data])
    pos = (y > 1e-7).astype(float)
    weight = np.array([w for _, _, w in hist])

    def avg(w, v):
        return float(w @ v / max(w.sum(), 1e-9))

    out = []
    for z in items:
        # Same operator, market state and family receive extra weight. No test labels used.
        delta = (x - numeric(z)) / np.where(sd < 1e-6, 1, sd)
        scale = np.exp(-0.5 * np.minimum(delta**2, 9).mean(axis=1))
        similar = np.array(
            [
                (1 + int(a["op"] == z["op"]))
                * (1 + 0.5 * int(a["state"] == z["state"]))
                * (1 + 0.5 * int(a["family"] == z["family"]))
                for a in data
            ]
        )
        w = weight * scale * similar
        w *= weight.sum() / w.sum()
        # Shrink towards unconditional estimates as conditional samples thin out.
        w += weight * (12 / weight.sum())
        p = float((w @ pos + 2) / (w.sum() + 4))
        up = avg(w * pos, y)
        down = avg(w * (1 - pos), np.maximum(-y, 0))
        fee = avg(w, cost)
        net = p * up - (1 - p) * down
        out.append(
            dict(
                **meta,
                p=p,
                win=up,
                loss=down,
                net=net,
                fee=fee,
                gross=fee + net,
                effective=float(w.sum() ** 2 / (w @ w)),
                frequency=avg(weight, pos),
                mean=avg(weight, y),
            )
        )
    return out


def predict(rows):
    records = []
    for r in rows:
        for pool, src in POOLS.items():
            keys = r["paths"][src]
            xs = [r["items"][k] for k in keys]
            for expand in [False, True]:
                hist = training(rows, r, pool, expand)
                for slot, (k, v) in enumerate(
                    zip(keys, forecast(hist, xs, r["first"]), strict=True), 1
                ):
                    records.append(
                        dict(
                            t=r["t"],
                            i=r["i"],
                            pool=pool,
                            expand=expand,
                            first=r["first"],
                            key=k,
                            slot=slot,
                            **v,
                        )
                    )
    return records
