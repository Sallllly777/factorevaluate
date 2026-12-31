"""Freeze candidate selection before replay. One new trial in each policy per period."""

from evolve53 import Prefix, examine, frozen, make, material
from fe_memory.base import check, digest, read, seal
from fourth.evolve import seed_node
from fourth.portfolio import Panel
from live54 import jobs, receipts
from menu54 import ARMS, VERSION, answer, compact, sha
from parents54 import OLD, ROOT
from selection53 import pick, policies, slate, source

from factor_evolution.library.registry import Library


def design():
    d = read(ROOT / "design.json")
    parents = read(ROOT / "parents.json")
    tasks = jobs()
    check(sha(tasks) == d["jobs"] == "f8708019d773bc94f6c24d7c7be46348853127125d7f9bd6d635783e8339515e")
    check(
        d["parents"]
        == digest(parents)
        == "c7850808b8001f2bbb6f6e6fe35d8113825d2f6af92c8cdc2bdf2b9bc6a5b60f"
        and d["version"] == VERSION
    )
    frozen()
    return parents, {j["task"]: j["packet"] for j in tasks}


def run(sample):
    exp, packets = design()
    api, cost = receipts()
    folds, pool = source()
    check(digest(folds) == exp["folds"])
    base = read(OLD / "base.json")
    data, src, _ = sample
    stop = max(f["cut"] for f in folds.values())
    p = Panel(data, stop)
    market = Prefix(data, stop)
    (ROOT / "log").mkdir(exist_ok=True)
    log = {}
    ref = {}
    with Library(":memory:", data["task"]) as lib:
        for k, s in exp["seeds"].items():
            check(s == seed_node(lib, dict(src["meta"][k], alias=k, family=s["family"]), p))
            h = data["task"].compile(s["tree"]).root.history
            check(material(market, data, dict(s, history=h), stop).equals(p.scores[s["id"]]))
        for t, f in folds.items():
            record = exp["ranks"][t]
            rows = read(OLD / "audit" / (t + ".json"))
            check(
                policies(f, rows) == base[t]
                and digest([{k: v for k, v in r.items() if k != "audit"} for r in rows])
                == digest(pool[t])
            )
            log[t] = {}
            cache = {}
            banks = {}
            for arm in ("Rule", *ARMS):
                a = t + "." + ("New" if arm == "Rule" else arm)
                s = exp["seeds"][record["old" if arm == "Old" else "new"]]
                packet = packets[a]
                check(compact(s["tree"]) == packet["tree"])
                choice = 1 if arm == "Rule" else api[a]["decision"].get("id")
                r = dict(id=None, seat=s["alias"], accepted=False, status="invalid", action=choice)
                if choice:
                    edit = answer(packet["options"][choice - 1])
                    node = make(lib, s, packet, edit)
                    key = (s["id"], node["id"])
                    if key not in cache:
                        r.update(node=node, id=node["plan_id"], edit=edit)
                        examine(data, p, market, s, f, r, ref, banks)
                        cache[key] = dict(r)
                    else:
                        r = dict(cache[key], action=choice, edit=edit)
                # An identical plan already in the pool gets no credit for additional discovery.
                novel = r["accepted"] and all(x["id"] != r["id"] for x in rows)
                selected = slate(rows + ([r] if novel else []))
                r.update(slate=[x["id"] for x in selected], choice=pick(selected), novel=novel)
                log[t][arm] = r
            seal(ROOT / "log" / (t + ".json"), log[t])
            print(t, [(r["action"], r["status"]) for r in log[t].values()], flush=True)
        lib.audit()
    seal(ROOT / "selection.json", dict(log=log, cost=cost, jobs=sha(jobs()), selections=digest(log)))
