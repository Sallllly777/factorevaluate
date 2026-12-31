"""Freeze every choice before the audit process can open the test accounts."""

import pandas as pd
from factor_evolution.library.budget import Budget
from factor_evolution.library.hs300 import read
from factor_evolution.library.records import Records
from factor_evolution.library.registry import Library
from factor_evolution.search.contracts import START
from factor_evolution.search.seeds import load_seeds
from fourth.evidence import Fault, invoke, validate
from fourth.evolve import diagnose, modify, propose, seed_node
from fourth.portfolio import Accounts, Panel

from . import history
from .base import (
    CFG,
    FOUR,
    LOCAL,
    REPORT,
    check,
    dates,
    digest,
    identity,
    inputs,
    measured,
    save_time,
    seal,
    workdb,
)
from .retrieve import choose
from .store import Store, classify, edge


def catalog():
    out = read(history.home() / "catalog.json")
    summary = read(REPORT / ("history-" + digest(history.spec())[:20] + ".json"))
    check(out["spec"] == history.spec() and digest(out) == summary["catalog"], "Grid identity")
    return out


def spec(grid):
    return identity("history", "race", "store", "retrieve") | {"grid": digest(grid)}


def home(grid):
    return LOCAL / "race" / digest(spec(grid))[:20]


def project(card, contract):
    return card | dict(use="replay", contract=contract, sealed=False, inferred=False)


def fit(name, mode, arm, grid, bank, ledger, lib, seeds, store, uid, timing):
    panel = bank.panel
    scope = f"{name}/{mode}/{arm}"
    meter = Budget(ledger.db, uid, mode + "/" + arm, name, CFG["budget"])
    first, last = dates(bank.data["mask"].index, START, panel.stop)
    base = bank.get(panel.target(None))

    def work(key, obj, unit, fn):
        out = invoke(meter, key, obj, unit, fn, Fault(), True)
        check("failed" not in out, "Incomplete charge")
        return out

    roster = {
        s["alias"]: work(
            "seed/" + s["alias"], dict(seed=s["id"]), "expressions", lambda s=s: seed_node(lib, s, panel)
        )
        for s in seeds
    }
    check(list(roster) == grid["rosters"][name] and len(roster) == 6)
    overshoot = set()
    accepted = {}
    rounds = []
    for g in range(1, 4):
        key = scope + "/" + str(g)
        q = dict(
            arm=arm,
            mode=mode,
            g=g,
            end=last,
            contract=uid,
            allowed=grid["folds"][name] if arm in ("R1", "unanimous") else [],
        )
        with measured(timing, key + "/retrieve"):
            cases = list(store.visible(q)) if arm != "R0" else []
            if arm == "count":
                cases = [x for x in cases if x["end"] == last]
        rows = []
        for seat, p in roster.items():
            request = key + "/" + seat
            short = (
                {
                    x["id"]: dict(
                        seat=x["seat"], packet=dict(outcome="accepted" if x["accepted"] else "rejected")
                    )
                    for x in cases
                }
                if arm == "count" and mode == "loop"
                else {}
            )
            act = validate(
                propose(p, "full", g, short, seat in overshoot), p["plan_id"], FOUR["actions"], short
            )

            def screen(p=p, act=act, request=request):
                c = modify(lib, p, act, request)
                return dict(child=c, screen=diagnose(panel, c, FOUR))

            result = work(request, act, "expressions", screen)
            child, d = result["child"], result["screen"]
            check(d["status"] == "ready", "Unsupported screen")
            if d["risky"]:
                overshoot.add(seat)
            edit = edge(p, child)
            store.put("edit_edge", digest(edit), edit)
            rows.append(
                dict(
                    seat=seat,
                    parent=p["plan_id"],
                    family=p["family"],
                    action=act["action"],
                    parameter=act["parameter"],
                    child=child,
                    screen=d,
                    edit=digest(edit),
                )
            )
        with measured(timing, key + "/rank"):
            ref, top = choose(rows, cases, arm)
        screen_hash = digest([(r["parent"], r["child"]["plan_id"], r["screen"]) for r in rows])
        choice = dict(
            query=q,
            visible=sorted(c["id"] for c in cases),
            candidate_hash=screen_hash,
            ref=ref["seat"],
            seat=top["seat"],
            rows=rows,
        )
        store.put("choice_log", key, choice)
        store.db.commit()
        seat = top["seat"]
        parent = roster[seat]
        child = top["child"]

        def account(n):
            k = bank.get(panel.target(n))
            return dict(key=k, receipt=bank.files[k])

        keys = [
            work(
                f"{g}/{side}",
                dict(plan=n["plan_id"], protocol=digest(bank.protocol)),
                "accounts",
                lambda n=n: account(n),
            )["key"]
            for side, n in [("left", parent), ("right", child)]
        ]
        result = history.pair(bank, base, *keys)
        card = dict(
            task=mode,
            arm=arm,
            g=g,
            start=first,
            end=last,
            seat=seat,
            market="CN",
            cost_bp=5,
            family=top["family"],
            action=top["action"],
            parameter=top["parameter"],
            parent=parent["plan_id"],
            child=child["plan_id"],
            protocol=digest(bank.protocol),
            risky=top["screen"]["risky"],
            turn=top["screen"]["turn"],
            **result,
        )
        cid = digest(card)
        store.put("comparison", cid, project(card | {"id": cid}, uid))
        store.put("experience", cid, dict(labels=classify(card), source=cid, state="local", query=key))
        for row in rows:
            store.put(
                "source_event",
                key + "/" + row["seat"],
                dict(
                    edit=row["edit"],
                    choice=key,
                    comparison=cid if row is top else None,
                    status="paired" if row is top else "unfunded",
                ),
            )
        if result["accepted"]:
            if mode == "loop":
                roster[seat] = child
                accepted[seat] = (result["anchor_gain"], child)
            else:
                accepted[key] = (result["anchor_gain"], child)
        rounds.append(choice | dict(pair=card, id=cid))
        store.db.commit()
    status = meter.status()
    check(
        status["charged"] == CFG["budget"]
        and not any(status["reserved"].values())
        and not status["failed"]
    )
    best = max(accepted.values(), key=lambda item: item[0])[1] if accepted else None
    return dict(rounds=rounds, winner=best, budget=status)


def main(args):
    data, src, cal = inputs()
    grid = catalog()
    root = home(grid)
    uid = digest(spec(grid))
    if args.verify:
        check((root / "sealed.json").exists(), "No prior race")
    db = workdb(root)
    store = Store(root / "replay.sqlite3")
    seal(root / "spec.json", spec(grid))
    for k, x in grid["rows"].items():
        check(digest({a: b for a, b in x.items() if a != "id"}) == k)
        store.put("comparison", k, project(x, uid))
        store.put("experience", k, dict(labels=classify(x), source=k, state="local"))
    folds, timing, logs = {}, [], []
    with (
        Records(root / "budget.sqlite3", uid) as ledger,
        Library(root / "formulas.sqlite3", data["task"]) as lib,
    ):
        for name, (cut, first, stop) in cal.items():
            seeds = load_seeds(src, name, src["choices"][name]["valuation"])
            panel = Panel(data, cut)
            bank = Accounts(data, panel, START, root / name / "train", db, args.verify)
            plans = {}
            check(str(data["mask"].index[cut + 1].date()) == src["choices"][name]["valuation"])
            for mode in CFG["modes"]:
                plans[mode] = {}
                for arm in [*CFG["arms"], "unanimous"]:
                    scope = f"{name}/{mode}/{arm}"
                    with measured(timing, scope + "/total"):
                        r = fit(name, mode, arm, grid, bank, ledger, lib, seeds, store, uid, timing)
                    plans[mode][arm] = r
                    seal(root / (scope + ".json"), r)
                    print(
                        scope,
                        [x["seat"] for x in r["rounds"]],
                        (r["winner"] or {}).get("alias"),
                        flush=True,
                    )
                    for x in r["rounds"]:
                        for c in x["rows"]:
                            picked = c["seat"] == x["seat"]
                            rec = c["receipt"]
                            logs.append(
                                dict(
                                    fold=name,
                                    mode=mode,
                                    arm=arm,
                                    g=x["query"]["g"],
                                    seat=c["seat"],
                                    ref=x["ref"],
                                    picked=picked,
                                    changed=x["seat"] != x["ref"],
                                    action=c["action"],
                                    parameter=c["parameter"],
                                    parent=c["parent"],
                                    plan=c["child"]["plan_id"],
                                    status=("accepted" if x["pair"]["accepted"] else "rejected")
                                    if picked
                                    else "unfunded",
                                    parent_gain=x["pair"]["parent_gain"] if picked else None,
                                    anchor_gain=x["pair"]["anchor_gain"] if picked else None,
                                    **rec,
                                )
                            )
                if mode == "pool":
                    for g in range(3):
                        check(
                            len({v["rounds"][g]["candidate_hash"] for v in plans[mode].values()}) == 1,
                            "Unequal fixed pools",
                        )
            folds[name] = dict(plans=plans, cut=cut, first=first, stop=stop, accounts=bank.files)
        lib.audit()
    frozen = dict(uid=uid, folds=folds, counts=store.verify())
    seal(root / "sealed.json", frozen)
    store.close()
    db.close()
    save_time(root, timing, args.verify)
    REPORT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(logs).to_csv(REPORT / "choices.csv", encoding="utf-8-sig", index=False)
    print(root, digest(frozen))
