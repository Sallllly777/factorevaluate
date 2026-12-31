"""Continue the locked 5C.4 generators so selection is the intervention."""

from collections import Counter

from bank56 import ROOT as OLD
from bank56 import lesson
from evolution56 import audit, choose, frontier, new_candidate
from fe_memory.base import check, digest, read, seal
from grammar53 import compact
from live57 import receipts
from market57 import ROOT
from menu56 import OPS, build
from protocol import sha
from study56 import priority, problem, recall

ARMS = ("R", "RM", "LM")


def prepare(bank, folds, seeds):
    use = Counter(x["seed"] for x in read(OLD / "first.json").values())
    tasks = []
    archive = read(OLD / "experience.json")["shared"]
    records = {}
    for t, f in folds.items():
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
        for arm in ("LM",):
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
    seal(
        ROOT / "batch.json",
        dict(jobs=sha(tasks), first=digest(records), plan=digest(read(ROOT / "protocol.json"))),
    )
    print("Jobs", sha(tasks), flush=True)
    return tasks, records


def evolve(bank, folds, records, tasks):
    batch = read(ROOT / "batch.json")
    check(
        batch == dict(jobs=sha(tasks), first=digest(records), plan=digest(read(ROOT / "protocol.json")))
    )
    api, fees = receipts()
    packet = {j["task"]: j["packet"] for j in tasks}
    plans = {}
    stores = read(OLD / "experience.json")["by_arm"]
    for t, f in folds.items():
        n = f["search"]
        entry = records[t]
        root, first = entry["seed"], entry["first"]
        check(entry["stat"] == bank.info(first, n))
        plans[t] = {}
        for arm in ARMS:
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
        print("Closed", t, [plans[t][a]["best"] for a in ARMS], flush=True)
    seal(
        ROOT / "experience.json",
        dict(shared=[v["history"][0] for v in records.values()], by_arm=dict(stores)),
    )
    seal(
        ROOT / "selection.json",
        dict(plans=plans, api=fees, digest=digest(plans), batch=batch, unique=len(bank.days)),
    )
    return plans, fees
