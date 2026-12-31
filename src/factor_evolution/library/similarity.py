"""Cross-sectional, structural and realized neighbours. Never infer unknown similarity."""

from itertools import combinations

import numpy as np
import pandas as pd

from ..evaluation.scores import quintile_target
from ..expression.contracts import digest


def shape(tree):
    if not isinstance(tree, dict):
        return "#"
    if "field" in tree:
        return tree
    if "literal" in tree:
        return ["literal", tree["unit"]]
    return [tree["op"], tree["version"], [shape(x) for x in tree["args"]]]


def atoms(tree):
    if not isinstance(tree, dict):
        return set()
    if "field" in tree:
        return {tree["field"]}
    return set().union(*(atoms(x) for x in tree["args"]))


def structure(trees):
    out = {}
    for a, b in combinations(sorted(trees), 2):
        x, y = trees[a], trees[b]
        u, v = atoms(x), atoms(y)
        out[a, b] = {
            "exact": x == y,
            "same_structure": shape(x) == shape(y),
            "field_jaccard": len(u & v) / max(1, len(u | v)),
        }
    return out


def overlap(x, y):
    """Same and opposite notionals on common gross, undefined on an empty side."""
    x, y = np.asarray(x, float), np.asarray(y, float)

    def normalize(a):
        gross = abs(a).sum(axis=1, keepdims=True)
        return a / np.where(gross > 0, gross, np.nan)

    m = np.minimum(abs(normalize(x)), abs(normalize(y)))
    return (m * (x * y > 0)).sum(axis=1), (m * (x * y < 0)).sum(axis=1)


def standardized(x):
    a = x.rank(axis=1).to_numpy(float)
    ok = np.isfinite(a)
    a = np.where(
        ok, a - np.nansum(a, axis=1, keepdims=True) / ok.sum(axis=1, keepdims=True).clip(1), 0.0
    )
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(norm > 0, norm, np.nan)


def daily_pairs(scores, mask):
    """Reuse ranks on identical intersections, recompute both sides on pair-specific support."""
    cache = {}
    support = {}
    for a, x in scores.items():
        if not x.index.equals(mask.index) or not x.columns.equals(mask.columns):
            raise ValueError("Panel mismatch")
        support[a] = mask & np.isfinite(x)

    def get(name, m, key):
        if (name, key) not in cache:
            x = scores[name].where(m)
            cache[name, key] = standardized(x), np.sign(quintile_target(x, m).to_numpy()).astype("int8")
        return cache[name, key]

    pairs = {}
    for a, b in combinations(sorted(scores), 2):
        m = support[a] & support[b]
        key = np.packbits(m.to_numpy()).tobytes()
        x, l = get(a, m, key)
        y, r = get(b, m, key)
        n = m.sum(axis=1).to_numpy()
        k = 2 * (n // 5).clip(1)
        pairs[a, b] = pd.DataFrame(
            {
                "rho": np.einsum("ij,ij->i", x, y),
                "same": (l * r > 0).sum(axis=1) / k,
                "opposite": (l * r < 0).sum(axis=1) / k,
                "n": n,
            },
            index=m.index,
        )
    return pairs


def summarize(pairs, days, struct=None, min_stocks=200, min_days=120):
    result = {}
    for ab, df in pairs.items():
        x = df.loc[days]
        good = x.loc[x.n.ge(min_stocks) & x.rho.notna()]
        ok = len(good) >= max(min_days, 0.8 * len(x))
        result[ab] = {
            **(struct or {}).get(ab, {}),
            "days": len(good),
            "observations": int(good.n.sum()),
            "min_stocks": int(x.n.min()) if len(x) else 0,
            "unknown": None if ok else "insufficient_intersection_or_constant",
            "rho": float(good.rho.mean()) if ok else None,
            "abs": float(good.rho.abs().mean()) if ok else None,
            "same": float(good.same.mean()) if ok else None,
            "opposite": float(good.opposite.mean()) if ok else None,
        }
    return result


def conflict(r, shift=0):
    return (
        r.get("exact", False)
        or r["unknown"] is not None
        or (r["abs"] >= 0.80 + shift and max(r["same"], r["opposite"]) >= 0.65 + shift)
    )


def diversity(group, pairs):
    p = [pairs[k] for k in combinations(sorted(group), 2)]
    if not p or any(r["unknown"] for r in p):
        return {"max_abs": None, "avg_abs": None, "overlap": None, "worst": None, "dimension": None}
    n = len(group)
    basis = [r.get("common_rho", r["rho"]) for r in p]
    return {
        "max_abs": max(r["abs"] for r in p),
        "avg_abs": sum(r["abs"] for r in p) / len(p),
        "overlap": sum(r["same"] for r in p) / len(p),
        "worst": max(max(r["same"], r["opposite"]) for r in p),
        "dimension": n * n / (n + 2 * sum(x * x for x in basis)) if None not in basis else None,
    }


def realized(x, y, left, right):
    if not left.index.equals(right.index) or not left[["entry", "valuation"]].equals(
        right[["entry", "valuation"]]
    ):
        raise ValueError("Different execution dates")
    same, opposite = overlap(x, y)

    def avg(a):
        return float(np.nanmean(a)) if np.isfinite(a).any() else None

    out = {"held_same": avg(same), "held_opposite": avg(opposite)}
    for k in ["gross_bp", "net_bp"]:
        r = left[k].corr(right[k])
        out[k + "_corr"] = float(r) if np.isfinite(r) else None
    out["review"] = out["net_bp_corr"] is not None and abs(out["net_bp_corr"]) >= 0.85
    return out


def fingerprint(tree):
    return digest(shape(tree))
