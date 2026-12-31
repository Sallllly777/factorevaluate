"""Closed, causal evaluation of one genuine AST change per arm and period."""

import numpy as np
from expand52 import compare
from fe_memory.base import FOUR, check, digest, inputs, read, seal
from fourth.evolve import seed_node
from fourth.portfolio import Panel
from grammar53 import VERSION, assemble
from live53 import jobs, receipts
from protocol import sha
from selection53 import ROOT, pick, review, simulate, slate, source

from factor_evolution.expression.dynamic import _requires_window
from factor_evolution.library.population import rank_ic
from factor_evolution.library.portfolios import plan_id, recipe
from factor_evolution.library.registry import Library
from factor_evolution.library.study import panel_hash
from factor_evolution.search.contracts import START
from factor_evolution.search.generations.materialize import Market, evaluate


def frozen():
    exp = read(ROOT / "experiment.json")
    check(
        exp["baseline"]
        == digest(read(ROOT / "base.json"))
        == "360569f9e5534aa3984dc1a5d7926392e57311f9ea53a482b9bd4974c374a36a"
    )
    tasks = jobs()
    check(
        sha(tasks) == exp["tasks"] == "7849d9cc719c04f4b3d9df85b261450fbf089e10f5658b34e85d95f78fa06aae"
        and exp["version"] == VERSION
    )
    return exp, {j["task"]: j["packet"] for j in tasks}


class Prefix:
    """Slice causal field recipes at the requested boundary. Raw-price edits are not admitted."""

    def __init__(self, data, stop):
        self.fields, self.factors = Market(data).inputs(stop)

    def inputs(self, stop):
        check(stop <= len(self.factors))
        return {k: v.iloc[:stop] for k, v in self.fields.items()}, self.factors.iloc[:stop]


def material(market, data, node, stop):
    item = dict(formula=node["tree"], id=node["id"], history=node["history"])
    plan = data["task"].compile(item["formula"])
    check(not _requires_window(plan) and not plan.stateful)
    return evaluate(market, data, item, stop)


def make(lib, seed, packet, ans):
    plan, edit = assemble(lib, seed, packet, ans)
    k = plan.root.digest
    recipe0 = recipe([seed["plan"]["inputs"][0], k])
    return dict(
        alias=seed["alias"],
        id=k,
        tree=plan.root.tree(),
        family=seed["family"],
        plan=recipe0,
        plan_id=plan_id(recipe0),
        depth=1,
        origin=seed["plan_id"],
        history=plan.root.history,
        path=edit["path"],
    )


def examine(data, p, market, seed, f, r, ref, banks):
    n = f["search"]
    cut = f["cut"]
    node = r["node"]
    x = material(market, data, node, n)
    check(len(x) == n)
    r["signal"] = panel_hash(x)
    if any(
        x.equals(v.iloc[:n]) for k, v in p.scores.items() if k in data["ids"].values() or k == p.fixed
    ):
        r["status"] = "duplicate"
        return
    coverage = float(x.iloc[START:].notna().to_numpy().sum() / p.mask.iloc[START:n].to_numpy().sum())
    r["coverage"] = coverage
    if coverage < FOUR["min_coverage"] or x.iloc[START:].nunique(axis=1).gt(1).mean() < 0.8:
        r["status"] = "support"
        return
    # Compute a separate prefix for review; exact equality protects all training ranks.
    y = material(market, data, node, cut)
    check(x.equals(y.iloc[:n]), "prefix changed")
    p.scores[node["id"]] = y.reindex(p.mask.index)
    p.targets.pop(node["plan_id"], None)
    score = p.score(node).iloc[START:n]
    ic = rank_ic(score, p.labels.iloc[: n - START])
    if ic.count() < 0.8 * len(ic) or not np.isfinite(ic.mean()):
        r["status"] = "support"
        return

    def train(item):
        key = (item["plan_id"] if item else "base", n)
        if key not in banks:
            banks[key] = simulate(data, p, p.target(item).iloc[:n], START, n)
        return banks[key]

    target = p.target(node).iloc[START:n]
    if any(target.equals(p.target(other).iloc[START:n]) for other in (None, seed)):
        r["status"] = "duplicate_target"
        return
    child = train(node)
    cmp = compare(train(None), train(seed), child)
    r.update(cmp)
    r["status"] = "accepted" if cmp["accepted"] else "gates"
    if cmp["accepted"]:
        r["audit"] = review(data, p, node, f, ref)
        r["review_hash"] = panel_hash(y)
    p.targets.pop(node["plan_id"], None)
    p.scores.pop(node["id"], None)
    banks.pop((node["plan_id"], n), None)


def evolve(stage, sample=None):
    exp, packets = frozen()
    model = stage == "model"
    api, cost = receipts() if model else ({}, None)
    arms = ("L2", "L2M") if model else ("G0", "G1")
    folds, _ = source()
    data, src, cal = sample or inputs()
    stop = max(v["cut"] for v in folds.values())
    p = Panel(data, stop)
    market = Prefix(data, stop)
    print("Market ready", stage, flush=True)
    log = {}
    ref = {}
    banks = {}
    seen = set()
    with Library(":memory:", data["task"]) as lib:
        for t, f in folds.items():
            d = exp["parents"][t]
            s = d["seed"]
            seed = seed_node(
                lib, dict(src["meta"][s["alias"]], alias=s["alias"], family=s["family"]), p
            )
            check(seed == s)
            if seed["id"] not in seen:
                original = material(
                    market,
                    data,
                    dict(seed, history=data["task"].compile(seed["tree"]).root.history),
                    f["search"],
                )
                check(
                    original.equals(p.scores[seed["id"]].iloc[: f["search"]]),
                    "Parent drift " + seed["alias"],
                )
                seen.add(seed["id"])
            pool = read(ROOT / "audit" / (t + ".json"))
            log[t] = {}
            for arm in arms:
                k = t + "." + arm
                packet = packets[k if model else t + ".L2"]
                ans = api[k]["decision"] if model else d["controls"][arm]
                r = dict(seat=seed["alias"], arm=arm, t=t, accepted=False, edit=ans, id=None)
                if model and api[k]["state"] != "valid":
                    r["status"] = "invalid"
                else:
                    try:
                        node = make(lib, seed, packet, ans)
                    except (ValueError, KeyError, TypeError, IndexError) as exc:
                        r.update(status="compile", error=type(exc).__name__)
                    else:
                        r.update(node=node, id=node["plan_id"])
                        examine(data, p, market, seed, f, r, ref, banks)
                new = slate(pool + ([r] if r["accepted"] else []))
                r.update(slate=[a["id"] for a in new], choice=pick(new))
                log[t][arm] = r
            seal(ROOT / ("log-" + stage) / (t + ".json"), log[t])
            print(t, seed["alias"], [v["status"] for v in log[t].values()], flush=True)
        lib.audit()
    seal(ROOT / (stage + ".json"), dict(log=log, cost=cost, parents=digest(exp)))
    print(stage, digest(log))
