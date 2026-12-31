"""Deterministic seed policies. Selectors receive only an already purged development window."""

from itertools import combinations, product
from random import Random
from statistics import median

import numpy as np
import pandas as pd

from ..evaluation.incremental import mix
from ..evaluation.scores import quintile_target
from .similarity import conflict, diversity, standardized

LANES = (
    ("A", "REVRET3", "MA5"),
    ("MOM60_5", "EFF20", "HIGH60"),
    ("GAP", "INTRA", "VWAP_GAP"),
    ("KLOW2", "B"),
    ("WVMA60", "V", "CORD20", "W030", "AMT5_60"),
    ("ILLIQ20", "VOL20", "RANGE20", "DOWN20", "LOWBETA"),
)
OLD = ("A", "B", "R", "V", "AV", "cap02")


def rank_ic(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return pd.Series(
        np.einsum("ij,ij->i", standardized(x.where(ok)), standardized(y.where(ok))), index=x.index
    ).where(ok.sum(axis=1) >= 200)


def features(score, base, label, mask):
    valid = mask & np.isfinite(score)
    common = valid & base.notna()
    blend = mix(base, score)
    ic = rank_ic(score, label)
    delta = rank_ic(blend.where(common), label) - rank_ic(base.where(common), label)

    def turn(x):
        return quintile_target(x, common).diff().abs().sum(axis=1, min_count=1)

    return pd.DataFrame(
        {
            "n": valid.sum(axis=1),
            "pool": mask.sum(axis=1),
            "distinct": score.nunique(axis=1),
            "ic": ic,
            "gain": delta,
            "turn": turn(blend) - turn(base),
        }
    )


def stats(df):
    coverage = float(df.n.sum() / max(1, df.pool.sum()))
    reliable = float(((df.n >= 200) & (df.distinct >= 100)).mean())
    folds = []
    for _, x in df.groupby([df.index.year, df.index.month > 6]):
        if len(x) >= 40 and x.gain.count() >= 0.8 * len(x):
            folds.append(float(x.gain.mean()))
    return {
        "coverage": coverage,
        "active": reliable,
        "ok": coverage >= 0.95 and reliable >= 0.95,
        "ic": float(df.ic.mean()) if df.ic.count() >= 0.8 * len(df) else None,
        "gain": median(folds) if len(folds) >= 2 else None,
        "folds": folds,
        "turnover": float(df.turn.mean()) if df.turn.count() else None,
    }


def choose(metrics, pairs, ids, seed=42, shift=0):
    def legal(g):
        return all(not conflict(pairs[k], shift) for k in combinations(sorted(g), 2))

    choices = [[x for x in lane if metrics[x]["ok"]] for lane in LANES]
    fixed = []
    for lane in choices:
        for x in lane:
            if legal(fixed + [x]):
                fixed.append(x)
                break
    choices[0] = choices[0][:1]
    groups = [g for g in product(*choices) if legal(g)]
    if not groups:
        partial = (tuple(x for x in g if x) for g in product(*[v + [None] for v in choices]))
        feasible = [g for g in partial if legal(g)]
        length = max(map(len, feasible))
        groups = sorted({g for g in feasible if len(g) == length})
    div = {g: diversity(g, pairs) for g in groups}

    def key(g):
        d = div[g]
        return d["max_abs"] or 0, d["worst"] or 0, -(d["dimension"] or 0), tuple(ids[x] for x in g)

    best = min(groups, key=key)
    ranks = {}
    for i, lane in enumerate(choices):
        if i == 3:
            ranks.update(dict.fromkeys(lane, 0))
            continue
        eligible = [
            x for x in lane if metrics[x]["gain"] is not None and metrics[x]["turnover"] is not None
        ]
        eligible.sort(key=lambda x: (-metrics[x]["gain"], metrics[x]["turnover"], ids[x]))
        ranks.update({x: 1 - k / len(eligible) for k, x in enumerate(eligible)})
    frontier = [
        g
        for g in groups
        if len(g) == 6 and key(g)[0] <= key(best)[0] + 0.10 and all(x in ranks for x in g)
    ]
    picked = min(frontier, key=lambda g: (-sum(ranks[x] for x in g), key(g)), default=best)
    ic = [x for x, v in metrics.items() if v["ok"] and v["ic"] is not None]
    result = {
        "S0": list(OLD),
        "S1": list(Random(seed).choice(groups)),
        "S2": sorted(ic, key=lambda x: (-metrics[x]["ic"], ids[x]))[:6],
        "S3": list(best),
        "S4": list(picked),
        "fixed": fixed,
    }
    decisions = {}
    for name, g in result.items():
        reasons = {}
        for x in metrics:
            neighbours = [(y, pairs[tuple(sorted((x, y)))]) for y in g if y != x]
            closest = max(
                neighbours,
                key=lambda z: z[1]["abs"] if z[1]["abs"] is not None else -1,
                default=(None, None),
            )
            conflicts = [y for y, r in neighbours if conflict(r, shift)]
            reasons[x] = {
                "nearest": closest[0],
                "blocking": conflicts,
                "status": "selected"
                if x in g
                else "coverage"
                if not metrics[x]["ok"]
                else "fixed_or_ic_rank"
                if name in ("S0", "S2")
                else "conflict"
                if conflicts
                else "proxy_missing"
                if name == "S4" and x not in ranks
                else "quota_or_policy",
            }
        decisions[name] = {
            "members": g,
            "empty": 6 - len(g),
            "development": diversity(g, pairs),
            "reasons": reasons,
        }
    return {
        "policies": decisions,
        "feasible": len(groups),
        "frontier": len(frontier),
        "fallback": not frontier,
        "seed": seed,
        "proxy_rank": ranks,
        "shift": shift,
    }
