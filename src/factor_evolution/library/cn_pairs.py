"""CN36 neighbourhoods with bounded rank caches and deterministic research representatives."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from ..evaluation.scores import quintile_target
from .cn_eval import fractional
from .similarity import conflict, overlap, realized, standardized, structure, summarize


def groups(scores):
    supports = {k: np.isfinite(x.values) for k, x in scores.items()}
    shared = defaultdict(list)
    for a, b in combinations(sorted(scores), 2):
        key = np.packbits(supports[a] & supports[b]).tobytes()
        shared[key].append((a, b))
    for pairs in shared.values():
        a, b = pairs[0]
        yield pairs, supports[a] & supports[b]


def neighbourhood(scores, events, trees, folder):
    pairs = {}
    days = next(iter(scores.values())).index
    for group, m in groups(scores):
        cache = {}
        n = m.sum(axis=1)
        for ab in group:
            for k in ab:
                if k not in cache:
                    x = scores[k].where(m)
                    w = fractional(x) if k in events else quintile_target(x, x.notna())
                    cache[k] = standardized(x), w.to_numpy()
            (x, wx), (y, wy) = (cache[k] for k in ab)
            same, opposite = overlap(wx, wy)
            pairs[ab] = pd.DataFrame(
                {"rho": np.einsum("ij,ij->i", x, y), "same": same, "opposite": opposite, "n": n},
                index=days,
            )
    result = summarize(pairs, days, structure(trees))
    del pairs, cache
    held = {}
    daily = {}
    for k in scores:
        p = folder / k
        h = pd.read_parquet(p / "positions.parquet")
        daily[k] = pd.read_parquet(p / "daily.parquet")
        if (
            not h.index.equals(days)
            or not h.columns.equals(scores[k].columns)
            or not daily[k].index.equals(days)
        ):
            raise ValueError("Held axes mismatch")
        held[k] = h.to_numpy()
    for (a, b), r in result.items():
        r.update(realized(held[a], held[b], daily[a], daily[b]))
    return result


def select(order, pairs, shift=0):
    keep = []
    removed = {}
    pending = []
    edges = []
    reviews = []
    for (a, b), r in pairs.items():
        if r["review"]:
            reviews.append([a, b])
        if r["unknown"] and not r["exact"]:
            pending.append([a, b])
        elif conflict(r, shift):
            edges.append([a, b])
    for k in order:
        blockers = [x for x in keep if sorted([x, k]) in edges]
        if blockers:
            removed[k] = blockers
        else:
            keep.append(k)
    return {"keep": keep, "removed": removed, "conflicts": edges, "unknown": pending, "review": reviews}


def dimension(scores, rosters):
    """One shared panel and shared nondegenerate dates for every roster."""
    keys = list(scores)
    valid = np.logical_and.reduce([np.isfinite(x.values) for x in scores.values()])
    z = np.stack([standardized(x.where(valid)) for x in scores.values()], axis=1)
    good = (valid.sum(axis=1) >= 200) & np.isfinite(z).all(axis=(1, 2))
    if not good.any():
        return {"days": 0}
    t = z[good].reshape(good.sum(), len(keys), -1)
    c = (t @ t.transpose(0, 2, 1)).mean(axis=0)
    out = {"days": int(good.sum()), "observations": int(valid[good].sum())}
    for name, roster in rosters.items():
        ix = [keys.index(k) for k in roster]
        block = c[np.ix_(ix, ix)]
        out[name] = float(np.trace(block) ** 2 / (block * block).sum())
    return out


def study_pairs(data, out, catalog):
    dates = data["mask"].index[60:-2]
    scores = {k: v.loc[dates] for k, v in data["scores"].items()}
    trees = {k: data["task"].compile(f).root.tree() for k, f in data["formulas"].items()}
    events = {k for k, v in catalog.items() if v["channel"] == "event"}
    pairs = neighbourhood(scores, events, trees, out / "raw")
    old = [k for k in scores if k not in catalog]
    main = select(scores, pairs)
    neighbours = {}
    for k in catalog:
        known = {
            j: pairs[tuple(sorted([k, j]))] for j in old if not pairs[tuple(sorted([k, j]))]["unknown"]
        }
        if known:
            j = max(known, key=lambda j: known[j]["abs"])
            neighbours[k] = dict(name=j, **known[j])
    rosters = {"old": old, "new": list(catalog), "all": list(scores), "retained": main["keep"]}
    dim = dimension(scores, rosters)
    return dict(
        **main,
        nearest_old=neighbours,
        dimension=dim,
        sensitivity={str(delta): select(scores, pairs, delta)["removed"] for delta in (-0.05, 0.05)},
    ), {a + "|" + b: r for (a, b), r in pairs.items()}
