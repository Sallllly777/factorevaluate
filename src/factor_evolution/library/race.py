"""Fixed opportunities, chronological selection and cold-start held-out accounting."""

import time
from functools import lru_cache

import numpy as np
import pandas as pd

from ..evaluation.incremental import compare, mix, simulate, summary
from ..expression.operators.statistics import decay
from .hs300 import read, write
from .population import rank_ic
from .study import FOLDS, persist, window

WINDOWS = (1, 3, 10)


def child(scores, parent, n):
    x = scores[parent]
    if n > 1:
        x = decay(x, n).rank(axis=1, pct=True)
    return mix(scores["cap02"], x, 0.2)


def basket(scores, members):
    if len(members) != 6:
        raise ValueError("Incomplete cohort")
    # A missing rank is neutral and gets no extra weight.
    return sum(scores[k].fillna(0.5) for k in members) / len(members)


def shortlist(ranking):
    # At most one full replay per parent. Repeated windows never crowd out a new parent.
    seen = set()
    out = []
    for score, k, w in sorted(ranking, key=lambda row: (-row[0], row[1], row[2])):
        if k not in seen and (k, w) != ("cap02", 1):
            seen.add(k)
            out.append((k, w))
            if len(out) == 3:
                break
    return out


def winner(trials):
    eligible = [r for r in trials if r["net"] > 0]
    return min(eligible, key=lambda r: (-r["net"], r["parent"], r["window"]), default=None)


def race(data, folder):
    started = time.perf_counter()
    choices = read(folder / "choices.json")
    scores, labels = data["scores"], data["label"]
    days = labels.index
    base = scores["cap02"]
    ic0 = rank_ic(base, labels)
    keys = sorted(scores)
    # Each day's score uses no future observations. Slicing below precedes any temporal reduction.
    ic = {(k, n): rank_ic(child(scores, k, n), labels) - ic0 for k in keys for n in WINDOWS}
    runs = {}
    counts = {"fit": 0, "test": 0, "basket": 0, "random": 0, "common": 0}
    aggregate = {}
    random_curves = {}
    random_gain = {}
    random_picks = {}
    counts["random_test"] = 0
    for name, lo, hi in FOLDS:
        first, stop = window(days, lo, hi)
        cutoff = first - 2
        train = days[60:cutoff]
        context = data["task"].id + name
        test = days[first:stop]
        if days[cutoff + 1] >= test[0] or choices[name]["valuation"] != str(days[cutoff + 1].date()):
            raise ValueError("Look-ahead in selection")
        out = folder / "race" / name
        runs[name] = {}
        control = simulate(data, base, first, stop, context)
        fit = simulate(data, base, 60, cutoff, context)
        counts["common"] += 2
        persist(out / "control", control, base)
        persist(out / "fit_control", fit)

        @lru_cache(maxsize=24)
        def trial(k, w, cutoff=cutoff, context=context, out=out, fit=fit):
            counts["fit"] += 1
            a = simulate(data, child(scores, k, w), 60, cutoff, context)
            persist(out / "fit" / (k + "_" + str(w)), a)
            return float((a.daily.net_bp - fit.daily.net_bp).mean())

        def select(members, train=train, trial=trial):
            proposed = []
            for k in members:
                for w in WINDOWS:
                    values = ic[k, w].loc[train].dropna()
                    if len(values) >= 0.8 * len(train):
                        proposed.append((float(values.mean()), k, w))
            trials = [{"parent": k, "window": w, "net": trial(k, w)} for k, w in shortlist(proposed)]
            pick = winner(trials)
            return proposed, trials, pick

        for policy, rec in choices[name]["policies"].items():
            members = rec["members"]
            proposed, trials, pick = select(members)
            score = child(scores, pick["parent"], pick["window"]) if pick else base
            a = simulate(data, score, first, stop, context)
            bscore = basket(scores, members).where(data["mask"])
            b = simulate(data, bscore, first, stop, context)
            counts["test"] += 1
            counts["basket"] += 1
            persist(out / policy / "selected", a, score)
            persist(out / policy / "basket", b, bscore)
            delta = compare(control, a)
            runs[name][policy] = {
                "members": members,
                "ranked": sorted(proposed, reverse=True),
                "trials": trials,
                "winner": pick,
                "basket": summary(b.daily),
                "rank_ic": float(rank_ic(bscore.loc[test], labels.loc[test]).mean()),
                "selected": delta,
                "logical_expressions": 6 + len(proposed),
                "logical_accounts": len(trials) * 2,
            }
            keep = pd.concat(
                {"baseline": control.daily, "selected": a.daily, "basket": b.daily}, axis=1
            )
            aggregate.setdefault(policy, []).append(keep)
        for seed, g in choices[name]["seeds"].items():
            score = basket(scores, g).where(data["mask"])
            b = simulate(data, score, first, stop, context)
            random_curves.setdefault(seed, []).append(b.daily.net_bp)
            counts["random"] += 1
            _, _, pick = select(g)
            random_picks.setdefault(seed, []).append(pick)
            if pick:
                counts["random_test"] += 1
                net = simulate(
                    data, child(scores, pick["parent"], pick["window"]), first, stop, context
                ).daily.net_bp
            else:
                net = control.daily.net_bp
            random_gain.setdefault(seed, []).append(net - control.daily.net_bp)
        trial.cache_clear()
        print("Completed", name, flush=True)
    roll = {}
    for policy, parts in aggregate.items():
        roll[policy] = {}
        for tag, list_ in (("validation", parts[:2]), ("stress", parts[2:]), ("all", parts)):
            y = pd.concat(list_)
            gain = y.selected.net_bp - y.baseline.net_bp
            from ..evaluation.incremental import uncertainty

            roll[policy][tag] = {
                "basket": summary(y.basket),
                "selected": summary(y.selected),
                "baseline": summary(y.baseline),
                "gain": float(gain.mean()),
                **uncertainty(gain),
            }
    random = {}
    for tag, idx in (("validation", slice(0, 2)), ("stress", slice(2, None)), ("all", slice(None))):
        vals = [float(pd.concat(v[idx]).mean()) for v in random_curves.values()]
        vals.append(roll["S1"][tag]["basket"]["net_bp"])
        gains = [float(pd.concat(v[idx]).mean()) for v in random_gain.values()]
        gains.append(roll["S1"][tag]["gain"])
        random[tag] = {
            "median": float(np.median(vals)),
            "min": min(vals),
            "max": max(vals),
            "net": vals,
            "gain": gains,
            "median_gain": float(np.median(gains)),
            "seeds": [*range(43, 62), 42],
        }
    result = {
        "arms": runs,
        "random_picks": random_picks,
        "rollup": roll,
        "s1_sensitivity": random,
        "account_executions": counts,
        "time": time.perf_counter() - started,
    }
    write(folder / "race.json", result)
    return result
