"""Multi-objective survival and deterministic feedback for the two-by-two study."""

from collections import defaultdict

import numpy as np
from bank56 import PLAN, ROOT, describe, lesson
from fe_memory.base import check, digest, read, seal
from live56 import receipts
from menu56 import OPS
from protocol import sha
from study56 import priority, problem, recall

from factor_evolution.search.contracts import START


def choose(d, used, memory):
    order = list(dict.fromkeys(priority(d) + list(OPS)))
    avail = [op for op in order if op not in used]
    if not avail:
        return None
    score = {op: -0.28 * i for i, op in enumerate(avail)}
    for row in memory:
        gain, risk, turn, hits = row["effect"]
        v = float(np.clip(gain - 4 * risk - 5 * turn + hits - 0.5, -1, 1))
        op = row["op"]
        if op in score:
            score[op] += 0.55 * v
        # When a repair failed, penalize close substitutes. Never apply the same edit twice.
        for family in (("neutral", "attenuate"), ("decay5", "decay15"), ("contrarian", "reverse")):
            if op in family:
                for alternative in family:
                    if alternative != op and alternative in score:
                        score[alternative] += 0.45 * v
    return max(score, key=score.get)


def frontier(stats):
    def vector(x):
        return (x["edge"], x["recent"], -x["risk"], -x["turn"], -x["dd"])

    def dominates(x, y):
        pairs = list(zip(vector(x), vector(y), strict=True))
        return all(a >= b for a, b in pairs) and any(a > b for a, b in pairs)

    return [k for k, x in stats.items() if not any(dominates(y, x) for y in stats.values())]


def audit(bank, key, f):
    days = []
    trades = []
    reasons = set()
    last = f["search"] + 1
    for a, b in f["review"]:
        check(last < a and b - a == 40 and b + 1 < f["first"])
        last = b + 1
        x = bank.get(key).iloc[a - START : b - START]
        z = bank.get("B0").iloc[a - START : b - START]
        check(len(x) == 40 and x.valuation.iloc[-1] < bank.p.mask.index[f["first"]])
        days.extend((x.net_bp - z.net_bp).tolist())
        trades.extend((x.traded - z.traded).tolist())
    import pandas as pd

    def windows(k):
        return pd.concat([bank.get(k).iloc[a - START : b - START] for a, b in f["review"]])

    review = describe(windows("B0"), windows(key))
    reasons.update(review["broken"])
    blocks = np.array(days).reshape(3, 40).mean(axis=1)
    se = np.array(days).reshape(24, 5).mean(axis=1).std(ddof=1) / np.sqrt(24)
    margin = float(np.mean(days) - 0.5 * se - 5 * max(0.0, np.mean(trades)))
    if (blocks > 0).sum() < 2:
        reasons.add("minority")
    if margin <= 0:
        reasons.add("margin")
    return dict(
        series=days, blocks=blocks.tolist(), edge=review["edge"], margin=margin, veto=sorted(reasons)
    )


def new_candidate(bank, key, n, root, parent, marks):
    d = dict(bank.info(key, n))
    causes = list(d["broken"])
    sig, target = bank.marks(key, n)
    if any(sig == a or target == b for a, b in marks):
        causes.append("duplicate")
    marks.add((sig, target))
    if d["net"] <= 0 or d["edge"] <= 0:
        causes.append("below_buffer")
    if d["edge"] <= bank.info(root, n)["edge"] or d["edge"] <= bank.info(parent, n)["edge"]:
        causes.append("no_gain")
    return dict(**d, signal=sig, orders=target, reject=causes, admitted=not causes)


def evolve(bank, folds, records, tasks):
    batch = read(ROOT / "batch.json")
    check(batch == dict(jobs=sha(tasks), first=digest(records), plan=digest(PLAN)))
    api, fees = receipts()
    packet = {j["task"]: j["packet"] for j in tasks}
    plans = {}
    stores = defaultdict(list)
    for t, f in folds.items():
        n = f["search"]
        entry = records[t]
        root, first = entry["seed"], entry["first"]
        check(entry["stat"] == bank.info(first, n))
        plans[t] = {}
        for arm in PLAN["arms"]:
            mem = arm.endswith("M")
            use_llm = arm.startswith("L")
            history = entry["history"] if mem else []
            used = [first.split("/")[-1]]
            if use_llm:
                task = t + "." + arm
                row = api[task]
                action = (
                    packet[task]["options"][row["decision"]["id"] - 1]
                    if row["state"] == "valid"
                    else None
                )
            else:
                action = choose(entry["stat"], used, history)
            keys = [first]
            third_memory = []
            if action is not None:
                check(action not in used)
                second = first + "/" + action
                keys.append(second)
                s = bank.info(second, n)
                pair = lesson(bank, first, second, n)
                if mem:
                    third_memory = [pair, *history[:1], *recall(stores[arm], root, pair["family"], n)]
                # A healthy second-generation repair is retained without spending a third slot.
                if problem(s) != "healthy" or s["edge"] <= max(
                    entry["stat"]["edge"], bank.info(root, n)["edge"]
                ):
                    third = choose(s, used + [action], third_memory)
                    keys.append(second + "/" + third)
                stores[arm].append(pair)
            marks = {bank.marks(root, n), bank.marks("B0", n)}
            stats = {}
            for key in keys:
                parent = key.rsplit("/", 1)[0]
                stats[key] = new_candidate(bank, key, n, root, parent, marks)
                if key.count("/") == 3:
                    stores[arm].append(lesson(bank, parent, key, n))
            candidates = {k: v for k, v in stats.items() if v["admitted"]}
            elite = frontier(candidates)
            for k in elite:
                stats[k]["audit"] = audit(bank, k, f)
            good = [k for k in elite if not stats[k]["audit"]["veto"]]
            best = max(good, key=lambda k, stats=stats: stats[k]["audit"]["margin"], default=None)
            shadow = max(
                stats, key=lambda k, stats=stats: (not stats[k]["broken"], stats[k]["objective"])
            )
            plans[t][arm] = dict(
                seed=root,
                armslot=action,
                stats=stats,
                elite=elite,
                best=best,
                shadow=shadow,
                third_memory=third_memory,
                attempted=len(keys) + int(action is None),
                read_first_history=mem,
                api=use_llm,
            )
        seal(ROOT / "choices" / (t + ".json"), plans[t])
        print("Closed", t, [plans[t][a]["best"] for a in PLAN["arms"]], flush=True)
    seal(
        ROOT / "experience.json",
        dict(shared=[v["history"][0] for v in records.values()], by_arm=dict(stores)),
    )
    seal(
        ROOT / "selection.json",
        dict(plans=plans, api=fees, digest=digest(plans), batch=batch, unique=len(bank.days)),
    )
    return plans
