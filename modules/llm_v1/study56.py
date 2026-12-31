"""5C.4. Isolated offline evaluator. No network transport or live credentials."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from collections import Counter

from bank56 import PLAN, ROOT, Bank, lesson
from evolve53 import Prefix
from fe_memory.base import check, digest, inputs, seal
from fourth.portfolio import Panel
from grammar53 import compact
from menu56 import OPS, build
from protocol import sha
from study55 import source55


def problem(d):
    if d["broken"]:
        return "exposure" if any(k != "dd" for k in d["broken"]) else "drawdown"
    if d["turn"] > 0.01:
        return "turnover"
    if d["edge"] <= 0:
        return "weak"
    if d["recent"] <= 0:
        return "decay"
    return "healthy"


def priority(d):
    return {
        "exposure": ["neutral", "attenuate", "liquid", "decay5"],
        "turnover": ["decay5", "decay15", "liquid"],
        "drawdown": ["attenuate", "neutral", "decay15"],
        "weak": ["reverse", "contrarian", "innovation"],
        "decay": ["contrarian", "innovation", "decay5"],
        "healthy": ["decay5", "liquid", "attenuate"],
    }[problem(d)]


def recall(history, seed, family, n):
    eligible = [x for x in history if x["cut"] < n]
    ranked = sorted(
        eligible,
        key=lambda x: (x["source"].split("/")[0] == seed, x["family"] == family, x["cut"]),
        reverse=True,
    )
    seen = set()
    found = []
    for x in ranked:
        if x["child"] not in seen:
            found.append(x)
            seen.add(x["child"])
        if len(found) == 4:
            break
    return found


def prepare(bank, folds, seeds):
    use = Counter()
    tasks = []
    archive = []
    records = {}
    for i, (t, f) in enumerate(folds.items()):
        n = f["search"]
        check(n + 1 < f["review"][0][0] and f["cut"] + 1 < f["first"])
        metrics = {k: bank.info(k, n) for k in seeds}
        failed = [k for k, d in metrics.items() if problem(d) != "healthy"]
        check(failed)
        seed = min(failed, key=lambda k, metrics=metrics: (use[k], -metrics[k]["objective"], k))
        use[seed] += 1
        d = metrics[seed]
        op = priority(d)[0]
        child = seed + "/" + op
        m = bank.info(child, n)
        entry = lesson(bank, seed, child, n)
        prior = recall(archive, seed, seeds[seed]["family"], n)
        hist = [entry] + prior
        packet = dict(
            role="replace",
            seed=compact(seeds[seed]["tree"]),
            first=op,
            options=[a for a in OPS if a != op],
            current=[round(z, 5) for z in [m["edge"], m["recent"], m["turn"], *m["style"]]],
            history=[],
        )
        for arm in ("L", "LM") if i % 2 == 0 else ("LM", "L"):
            p = dict(packet, history=[[x["op"], x["effect"]] for x in hist] if arm == "LM" else [])
            build(p)
            tasks.append(dict(task=t + "." + arm, packet=p))
        records[t] = dict(
            seed=seed,
            first=child,
            diagnosis=problem(d),
            failure=problem(m),
            history=hist,
            screen=metrics,
            stat=m,
            cut=n,
        )
        archive.append(entry)
        print(t, seed, problem(d), op, problem(m), flush=True)
    seal(ROOT / "first.json", records)
    seal(ROOT / "jobs.json", tasks)
    seal(ROOT / "batch.json", dict(jobs=sha(tasks), first=digest(records), plan=digest(PLAN)))
    print("Jobs", sha(tasks), flush=True)
    return records, tasks


def run(sample, p, market):
    folds, exp, _ = source55()
    seal(
        ROOT / "plan.json",
        dict(config=PLAN, folds=digest(folds), seed_ids={k: z["id"] for k, z in exp["seeds"].items()}),
    )
    bank = Bank(sample[0], p, market, exp["seeds"], min(f["search"] for f in folds.values()))
    records, tasks = prepare(bank, folds, exp["seeds"])
    if __name__ == "__main__" and "prepare" in sys.argv:
        return
    from evolution56 import evolve

    plans = evolve(bank, folds, records, tasks)
    from report56 import report

    report(sample, bank, folds, records, plans)


if __name__ == "__main__":
    sample = inputs()
    stop = max(z[-1] for z in sample[2].values())
    run(sample, Panel(sample[0], stop), Prefix(sample[0], stop))
    check(not guard)
