"""Dedicated historical catalogue. Actions are sampled before any rewards are read."""

from factor_evolution.library.registry import Library
from factor_evolution.search.contracts import START
from factor_evolution.search.generations.engine import gates
from factor_evolution.search.report import metrics
from factor_evolution.search.seeds import load_seeds
from fourth.evolve import diagnose, modify, seed_node
from fourth.portfolio import Accounts, Panel

from .base import (
    CFG,
    FOUR,
    LOCAL,
    REPORT,
    dates,
    digest,
    identity,
    inputs,
    measured,
    save_time,
    seal,
    workdb,
)

MENU = (("decay", 10), ("weight", 0.1), ("weight", 0.05), ("structure", "cs_style_neut"))


def spec():
    return identity("history") | {"menu": [list(x) for x in MENU]}


def home():
    return LOCAL / "history" / digest(spec())[:20]


def blocks(cut):
    for start in range(START, cut - CFG["block"] + 1, CFG["block"] + CFG["gap"]):
        yield start, start + CFG["block"]


def pair(bank, base, parent, child):
    left, right = bank.pair(parent, child), bank.pair(base, child)
    reasons = gates(
        left,
        dict(**right, control=metrics(bank.cache[base]), treatment=metrics(bank.cache[child])),
        FOUR["gate"],
    )
    return dict(
        parent_gain=left["net"],
        anchor_gain=right["net"],
        gross=left["gross"],
        cost=left["cost"],
        reasons=reasons,
        accepted=not reasons,
        accounts=[parent, child, base],
    )


def build(data, src, lib, db, start, stop, seeds, verify):
    p = Panel(data, stop)
    bank = Accounts(data, p, start, home() / str(start), db, verify)
    ref = bank.get(p.target(None))
    first, last = dates(data["mask"].index, start, stop)
    rows = []
    for s in seeds:
        parent = seed_node(lib, s, p)
        pk = bank.get(p.target(parent))
        for action, x in MENU:
            child = modify(
                lib,
                parent,
                dict(action=action, parameter=x, hypothesis="historical grid"),
                "grid/" + s["alias"] + "/" + str(start),
            )
            screen = diagnose(p, child, FOUR)
            if screen["status"] != "ready":
                raise ValueError(screen)
            ck = bank.get(p.target(child))
            card = dict(
                task="grid",
                arm="shared",
                g=0,
                start=first,
                end=last,
                parent=parent["plan_id"],
                child=child["plan_id"],
                seat=s["alias"],
                family=s["family"],
                action=action,
                parameter=x,
                protocol=digest(bank.protocol),
                risky=screen["risky"],
                turn=screen["turn"],
                market="CN",
                cost_bp=5,
                **pair(bank, ref, pk, ck),
            )
            rows.append(card | {"id": digest(card)})
    return dict(rows=rows, protocol=bank.protocol, receipts=bank.files)


def main(args):
    data, src, cal = inputs()
    root = home()
    timing, folds, cache, rosters = [], {}, {}, {}
    db = workdb(root)
    with Library(root / "formulas.sqlite3", data["task"]) as lib:
        for name, (cut, _, _) in cal.items():
            seeds = load_seeds(src, name, src["choices"][name]["valuation"])
            rosters[name] = [x["alias"] for x in seeds]
            ids = []
            for start, stop in blocks(cut):
                missing = [s for s in seeds if (start, s["alias"]) not in cache]
                if missing:
                    with measured(timing, name + "/" + str(start)):
                        batch = build(data, src, lib, db, start, stop, missing, args.verify)
                        seal(root / f"{name}-{start}.json", batch)
                        for s in missing:
                            cache[start, s["alias"]] = [
                                x for x in batch["rows"] if x["seat"] == s["alias"]
                            ]
                        print(name, start, stop, len(batch["rows"]), flush=True)
                for s in seeds:
                    ids.extend(x["id"] for x in cache[start, s["alias"]])
            folds[name] = ids
        lib.audit()
    rows = {x["id"]: x for group in cache.values() for x in group}
    out = dict(spec=spec(), folds=folds, rows=rows, rosters=rosters)
    seal(root / "catalog.json", out)
    n = len({k for x in rows.values() for k in x["accounts"]})
    seal(
        REPORT / ("history-" + digest(spec())[:20] + ".json"),
        dict(
            catalog=digest(out),
            grid_pairs=len(rows),
            accounts=n,
            unique_parent_blocks=len(cache),
            shared_by_fold={k: len(v) for k, v in folds.items()},
        ),
    )
    save_time(root, timing, args.verify)
    db.close()
    print(root, len(rows), n)
