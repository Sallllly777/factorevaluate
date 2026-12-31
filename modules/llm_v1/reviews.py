"""A fixed-decision replay and a time-separated search / validation / evaluation replay."""

import pandas as pd
from fe_memory import history, race
from fe_memory.base import FOUR, check, dates, digest, inputs, read, seal, workdb
from fe_memory.store import Store
from fourth.evolve import diagnose, modify, seed_node
from fourth.portfolio import Accounts, Panel
from policy import conflict_veto, select, stability
from prefix import BASE, RULES, roster_path, schedule, version

from factor_evolution.library.records import Records
from factor_evolution.library.registry import Library
from factor_evolution.search.contracts import START
from factor_evolution.search.generations.engine import gates
from factor_evolution.search.report import metrics
from factor_evolution.search.seeds import load_seeds


def home():
    return BASE / version("reviews.py", "policy.py")


def baseline():
    grid = race.catalog()
    frozen = read(race.home(grid) / "sealed.json")
    check(digest(frozen) == RULES["legacy_decisions"], "5B changed")
    return frozen, grid


def split_grid(data, seeds, cut, existing, lib, root, db, verify):
    # Reuse a historical account only with the same parent, method and settled dates.
    cache = {
        (x["seat"], x["start"], x["end"], x["action"], x["parameter"]): x
        for x in existing["rows"].values()
    }
    grid = {}
    for start, stop in history.blocks(cut):
        first, last = dates(data["mask"].index, start, stop)
        bank = None
        for s in seeds:
            for op, param in history.MENU:
                k = s["alias"], first, last, op, param
                if k in cache:
                    x = cache[k]
                    check(x["family"] == s["family"] and x["cost_bp"] == 5)
                else:
                    if bank is None:
                        panel = Panel(data, stop)
                        bank = Accounts(data, panel, start, root / "history" / str(start), db, verify)
                        base = bank.get(panel.target(None))
                    p = seed_node(lib, s, panel)
                    child = modify(
                        lib,
                        p,
                        dict(action=op, parameter=param, hypothesis="historical grid"),
                        "prefix/" + str(start) + "/" + s["alias"],
                    )
                    screen = diagnose(panel, child, FOUR)
                    check(screen["status"] == "ready")
                    pair = history.pair(
                        bank, base, bank.get(panel.target(p)), bank.get(panel.target(child))
                    )
                    x = dict(
                        task="grid",
                        arm="shared",
                        g=0,
                        start=first,
                        end=last,
                        seat=s["alias"],
                        market="CN",
                        cost_bp=5,
                        parent=p["plan_id"],
                        child=child["plan_id"],
                        family=s["family"],
                        action=op,
                        parameter=param,
                        protocol=digest(bank.protocol),
                        risky=screen["risky"],
                        turn=screen["turn"],
                        **pair,
                    )
                    x["id"] = digest(x)
                check(last <= str(data["mask"].index[cut + 1].date()))
                grid[x["id"]] = x
    return grid


def train(data, src, cal, existing, db, root, verify):
    selection = read(roster_path())
    check(selection["snapshot"] == src["snapshot"])
    source = src | dict(choices=selection["choices"])
    uid = digest([root.name, selection, RULES])
    store = Store(root / "cards.sqlite3")
    res = {}
    timing = []
    with (
        Library(root / "registry.sqlite3", data["task"]) as lib,
        Records(root / "budget.sqlite3", uid) as ledger,
    ):
        for name, (cut, _, _) in cal.items():
            end, windows = schedule(cut)
            choice = selection["choices"][name]
            check(end == choice["cut"] and end + 1 < windows[0][0])
            seeds = load_seeds(source, name, choice["valuation"])
            cards = split_grid(data, seeds, end, existing, lib, root, db, verify)
            for k, x in cards.items():
                store.put("comparison", k, race.project(x, uid))
            grid = {"rosters": {name: [s["alias"] for s in seeds]}, "folds": {name: list(cards)}}
            bank = Accounts(data, Panel(data, end), START, root / name / "train", db, verify)
            runs = {
                a: race.fit(name, "loop", a, grid, bank, ledger, lib, seeds, store, uid, timing)
                for a in ("R0", "R1")
            }
            res[name] = dict(
                runs=runs,
                grid=cards,
                search_cut=end,
                review=windows,
                valuation=choice["valuation"],
                accounts=bank.files,
            )
            print(
                "Split",
                name,
                [(k, (v["winner"] or {}).get("alias")) for k, v in runs.items()],
                flush=True,
            )
        lib.audit()
    store.verify()
    store.close()
    seal(root / "training.json", res)
    return res


def eligible(plan):
    rows = []
    for trial in plan["rounds"]:
        pair = trial["pair"]
        if not pair["accepted"]:
            continue
        chosen = next(r for r in trial["rows"] if r["seat"] == trial["seat"])
        check(chosen["child"]["plan_id"] == pair["child"] and not pair["reasons"])
        rows.append(
            dict(
                id=pair["child"],
                seat=pair["seat"],
                parent=pair["parent"],
                g=pair["g"],
                accepted=True,
                anchor_gain=pair["anchor_gain"],
                parent_gain=pair["parent_gain"],
                signs=chosen["receipt"]["signs"],
                node=chosen["child"],
                action=chosen["action"],
                cutoff=pair["end"],
            )
        )
    return rows


def validate(data, windows, cut, rows, root, db, verify, split):
    # Common full notional, identical open-to-open execution, exactly as in the search.
    paths = {k: [] for k in [None, *[r["id"] for r in rows]]}
    receipts = []
    for start, stop in windows:
        check(stop <= cut and (not receipts or receipts[-1]["stop"] + 1 < start))
        panel = Panel(data, stop)
        bank = Accounts(data, panel, start, root / str(start), db, verify)
        for row in [dict(id=None, node=None), *rows]:
            key = bank.get(panel.target(row["node"]))
            x = bank.cache[key]
            check(x.valuation.iloc[-1] <= data["mask"].index[cut + 1])
            if split and row["id"]:
                check(row["cutoff"] < str(x.index[0].date()), "Search / validation overlap")
            paths[row["id"]].append(x)
        receipts.append(dict(start=start, stop=stop, accounts=bank.files))
    prior = pd.concat(paths[None])
    for r in rows:
        blocks = []
        for base, x in zip(paths[None], paths[r["id"]], strict=True):
            check(base.index.equals(x.index))
            blocks.append(
                dict(
                    start=str(x.index[0].date()),
                    end=str(x.valuation.iloc[-1].date()),
                    days=len(x),
                    net=float((x.net_bp - base.net_bp).mean()),
                    gross=float((x.gross_bp - base.gross_bp).mean()),
                    traded=float(x.traded.mean()),
                )
            )
        series = pd.concat(paths[r["id"]])
        # Recheck the risk portion of the frozen gate on the concatenated review windows.
        all_gates = gates(
            {"net": r["parent_gain"]},
            dict(net=r["anchor_gain"], control=metrics(prior), treatment=metrics(series)),
            FOUR["gate"],
        )
        risk = [k for k in all_gates if k not in ("negative_net", "no_parent_gain", "below_anchor")]
        r.update(
            blocks=blocks,
            stable=stability(blocks, risk),
            traded=float(series.traded.mean()),
            conflict=conflict_veto(r["signs"]),
        )
    return receipts


def main(verify=False):
    frozen, grid = baseline()
    root = home()
    if verify:
        check((root / "decisions.json").exists())
    data, src, cal = inputs()
    db = workdb(root)
    fresh = train(data, src, cal, grid, db, root, verify)
    decisions = {}
    for mode in ("locked", "split"):
        decisions[mode] = {}
        for name, (cut, first, stop) in cal.items():
            split = mode == "split"
            runs = fresh[name]["runs"] if split else frozen["folds"][name]["plans"]["loop"]
            windows = fresh[name]["review"] if split else list(history.blocks(cut))
            rows = eligible(runs["R1"])
            receipts = (
                validate(data, windows, cut, rows, root / mode / name, db, verify, split)
                if rows
                else []
            )
            choices = {k: select(rows, k) for k in ("B0", "R1", "R2a", "R2b")}
            choices["R0"] = (runs["R0"]["winner"] or {}).get("plan_id")
            check(choices["R1"] == (runs["R1"]["winner"] or {}).get("plan_id"), "Winner drift")
            nodes = {r["id"]: r["node"] for r in rows}
            if choices["R0"]:
                nodes[choices["R0"]] = runs["R0"]["winner"]
            decisions[mode][name] = dict(
                cut=cut,
                first=first,
                stop=stop,
                choices=choices,
                nodes=nodes,
                rows=rows,
                receipts=receipts,
            )
            print(mode, name, [(r["seat"], r["signs"], r["stable"]) for r in rows], flush=True)
    seal(root / "decisions.json", decisions)
    check(db.execute("pragma integrity_check").fetchone()[0] == "ok")
    db.close()
    print(root, digest(decisions))
