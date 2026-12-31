"""Family-balanced six-seat selection. Fold statistics see fully valued observations only."""

import time
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.scores import quintile_target
from ..expression.contracts import digest
from ..expression.research import file_hash
from .cn_eval import fractional
from .cn_fields import prepare36
from .cn_pairs import groups, select
from .hs300 import read, write
from .population import features, stats
from .similarity import conflict, overlap, standardized, summarize
from .study import FOLDS, sources, window

PLAN = Path("design/cn_seed_v1.json")
HOME = Path(".local/library/cn_seeds")
REF = Path("reports/cn36_v1.json")


def check_plan(cfg, data):
    old = [k for k in data["scores"] if not k.startswith("CN")]
    arms = cfg["arms"]
    ref = read(REF)
    all_keys = [k for lane in cfg["lanes"].values() for k in lane] + [cfg["anchor"]]
    if (
        len(all_keys) != len(set(all_keys))
        or set(all_keys) != set(data["scores"])
        or cfg["source"] != ref["study_id"]
        or arms["S1"] != old
        or arms["S3"] != ref["dedup"]["keep"]
        or [len(set(x)) for x in arms.values()] != [24, 24, 30]
        or len(set(arms["S2"]) & set(old)) != 12
        or not set(cfg["checks"]["nested"]) < set(arms["S3"])
        or set(cfg["checks"]["union"]) != set(all_keys)
        or cfg["folds"] != [list(x) for x in FOLDS]
        or (
            cfg["anchor"],
            cfg["windows"],
            cfg["weight"],
            cfg["fit_pairs"],
            cfg["fee_bp"],
            cfg["model_calls"],
        )
        != ("cap02", [1, 3, 10], 0.2, 3, 5, 0)
    ):
        raise ValueError("Experiment contract mismatch")
    if not all(data["ids"][k] == ref["catalog"][k]["id"] for k in all_keys):
        raise ValueError("Signals changed")


def splits(days):
    result = {}
    for fold, lo, hi in FOLDS:
        first, stop = window(days, lo, hi)
        result[fold] = (first - 2, first, stop)
    result["next"] = (len(days) - 2, None, None)
    return result


def daily_similarity(scores, events):
    """Same intersection for both ranks. Cancel fractional boundary ties on event signals."""
    pairs = {}
    for batch, mask in groups(scores):
        cache = {}
        n = mask.sum(axis=1)
        for ab in batch:
            for k in ab:
                if k not in cache:
                    x = scores[k].where(mask)
                    w = fractional(x) if k in events else quintile_target(x, x.notna())
                    cache[k] = standardized(x), w.to_numpy()
            (x, a), (y, b) = (cache[k] for k in ab)
            same, opposite = overlap(a, b)
            pairs[ab] = pd.DataFrame(
                {"rho": np.einsum("ij,ij->i", x, y), "same": same, "opposite": opposite, "n": n},
                index=scores[ab[0]].index,
            )
    return pairs


def screen():
    data, _, meta = prepare36()
    cfg = read(PLAN)
    check_plan(cfg, data)
    here = Path(__file__)
    versions = {
        p.name: file_hash(p)
        for p in [PLAN, here, here.with_name("cn_eval.py"), here.with_name("cn_pairs.py"), *sources()]
    }
    key = digest([meta["key"], data["artifacts"], versions])
    root = HOME / key[:16]
    root.mkdir(exist_ok=True, parents=True)
    path = root / "training.json"
    if not path.exists():
        start = time.perf_counter()
        days = data["mask"].index
        scores = data["scores"]
        table = {
            k: features(x, scores["cap02"], data["label"], data["mask"]) for k, x in scores.items()
        }
        pairs = daily_similarity({k: x.iloc[60:-2] for k, x in scores.items()}, cfg["events"])
        folds = {}
        for name, (cut, first, stop) in splits(days).items():
            train = days[60:cut]
            p = summarize(pairs, train)
            moments = {k: stats(x.loc[train]) for k, x in table.items()}
            for k in cfg["events"]:
                t = table[k].loc[train]
                m = moments[k]
                m["active"] = float(((t.n >= 200) & (t.distinct >= 2)).mean())
                m["ok"] = m["coverage"] >= 0.95 and m["active"] >= cfg["event_min_days"]
            fold = {
                "metrics": moments,
                "pairs": {"|".join(k): v for k, v in p.items()},
                "train_days": len(train),
                "start": str(train[0].date()),
                "last_signal": str(train[-1].date()),
                "valuation": str(days[cut + 1].date()),
                "first_test": str(days[first].date()) if first else None,
                "last_test": str(days[stop - 1].date()) if stop else None,
            }
            folds[name] = fold
        write(
            path,
            {
                "key": key,
                "versions": versions,
                "folds": folds,
                "checksum": digest(folds),
                "seconds": time.perf_counter() - start,
            },
        )
    saved = read(path)
    if saved["key"] != key or digest(saved["folds"]) != saved["checksum"]:
        raise ValueError("Stale selection cache")
    return data, root, cfg, saved


def pick(roster, metrics, pairs, ids, cfg, *, limit=None):
    lanes = []
    ranks = {}
    for keys in cfg["lanes"].values():
        lane = [
            k
            for k in keys
            if k in roster
            and metrics[k]["ok"]
            and metrics[k]["gain"] is not None
            and metrics[k]["turnover"] is not None
        ]
        lane.sort(key=lambda k: (-metrics[k]["gain"], metrics[k]["turnover"], ids[k]))
        if not lane:
            raise ValueError("Empty seat")
        ranks.update({k: 1 - i / len(lane) for i, k in enumerate(lane)})
        lanes.append(lane)
    feasible = []
    for g in product(*lanes):
        edges = [pairs[p] for p in combinations(sorted(g), 2)]
        if any(conflict(e) for e in edges):
            continue
        peak = max(e["abs"] for e in edges)
        feasible.append(
            (
                peak,
                -sum(ranks[x] for x in g),
                sum(metrics[x]["turnover"] for x in g),
                tuple(ids[x] for x in g),
                g,
            )
        )
    if not feasible:
        raise ValueError("No legal six-seat portfolio")
    best = min(feasible)[0]
    limit = best + 0.10 if limit is None else limit
    frontier = [v for v in feasible if v[0] <= limit]
    if not frontier:
        raise ValueError("No eligible group below fixed limit")
    peak, _, _, _, members = min(frontier, key=lambda v: (round(v[1], 12), v[2], v[3]))
    return {
        "members": list(members),
        "roster": roster,
        "eligible": sum(map(len, lanes)),
        "ranks": ranks,
        "feasible": len(feasible),
        "frontier": len(frontier),
        "min_abs_ceiling": best,
        "limit": limit,
        "max_abs": peak,
        "cn_count": sum(x.startswith("CN") for x in members),
        "screen": len(roster),
        "pairs": len(roster) * (len(roster) - 1) // 2,
    }


def build_choices(cfg, cache, ids):
    choices = {}
    for name, fold in cache["folds"].items():
        pairs = {
            tuple(k.split("|")): dict(v, exact=False, review=False) for k, v in fold["pairs"].items()
        }
        rolling = select(cfg["checks"]["union"], pairs)["keep"]
        arms = {**cfg["arms"], **cfg["checks"], "rolling": rolling}
        policies = {a: pick(r, fold["metrics"], pairs, ids, cfg) for a, r in arms.items()}
        # Post-hoc diagnostic only. Hold the original 24-name nested threshold fixed.
        policies["fixed"] = pick(
            arms["S3"], fold["metrics"], pairs, ids, cfg, limit=policies["nested"]["limit"]
        )
        choices[name] = {
            **{k: v for k, v in fold.items() if k not in ("pairs", "metrics")},
            "policies": policies,
            "seeds": {},
        }
    return choices
