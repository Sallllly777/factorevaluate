"""Bounded, versioned score transforms for post-compile risk repair."""

from control55 import CONFIG, Router
from evolve53 import material
from fe_memory.base import check, digest

from factor_evolution.expression.operators.exposure import residual
from factor_evolution.expression.operators.statistics import decay
from factor_evolution.library.portfolios import plan_id, recipe
from factor_evolution.library.study import panel_hash
from factor_evolution.search.contracts import START, canonical
from factor_evolution.search.generations.engine import STYLES

BRANCHES = ("joint", "four", "half")


def operation(x, controls, op):
    if op == "decay5":
        return canonical(decay(canonical(x), 5).rank(axis=1, pct=True))
    if op not in BRANCHES:
        raise ValueError("Unknown score repair")
    keys = STYLES if op == "four" else CONFIG["styles"]
    y = residual(x, None, *(controls[k] for k in keys))
    if op == "half":
        y = 0.5 * y + 0.5 * (x - 0.5)
    return canonical(y.rank(axis=1, pct=True))


def rules(p):
    def create(parent, op):
        return dict(
            v=1,
            source=parent,
            op=op,
            axis="published_rank",
            controls=list(STYLES) if op == "four" else [] if op == "decay5" else CONFIG["styles"],
        )

    return Router({op: lambda parent, op=op: create(parent, op) for op in (*BRANCHES, "decay5")})


def vol_tree(seed):
    return dict(
        op="safe_div",
        version=1,
        args=[seed["tree"], dict(op="ts_std", version=1, args=[{"field": "returns"}, 20])],
    )


def build(data, p, market, exp, folds, prior):
    seed = exp["seeds"]["CN02"]
    # One grammar expansion subsumes the repeated 5C.3b requests. Published ranks follow the old compiler.
    tree = data["task"].compile(vol_tree(seed)).root
    plan = recipe([p.fixed, tree.digest])
    child = dict(
        alias="CN02",
        id=tree.digest,
        tree=tree.tree(),
        family=seed["family"],
        plan=plan,
        plan_id=plan_id(plan),
        depth=1,
        origin=seed["plan_id"],
        history=tree.history,
        path=[],
    )
    nodes = {"G0": seed, "G1": child}
    ancestry = {"G0": "B0", "G1": "G0"}
    router = rules(p)
    p.scores[child["id"]] = material(market, data, child, p.stop)
    cut = min(f["search"] for f in folds.values())
    check(material(market, data, child, cut).equals(p.scores[child["id"]].iloc[:cut]))
    for t, f in folds.items():
        if exp["ranks"][t]["new"] == "CN02":
            old = prior[t]["Fix"]
            check(
                old["node"] == child
                and panel_hash(p.scores[child["id"]].iloc[: f["search"]]) == old["signal"]
            )

    def extend(label, parent, op):
        src = nodes[parent]
        spec = router.resolve(src["id"], op)
        uid = digest(spec)
        plan = recipe([p.fixed, uid])
        n = dict(
            alias="CN02",
            family=seed["family"],
            id=uid,
            transform=spec,
            plan=plan,
            plan_id=plan_id(plan),
            depth=src["depth"] + 1,
            origin=src["plan_id"],
        )
        x = p.scores[src["id"]]
        y = operation(x, p.risk, op)
        z = operation(x.iloc[:cut], {k: v.iloc[:cut] for k, v in p.risk.items()}, op)
        check(y.iloc[:cut].equals(z), "prefix drift: " + label)
        check(uid not in p.scores)
        p.scores[uid] = y
        nodes[label] = n
        ancestry[label] = parent

    for op in BRANCHES:
        extend("G2_" + op, "G1", op)
        extend("G3_" + op, "G2_" + op, "decay5")
    extend("SmoothOnly", "G1", "decay5")
    # Reuse logical edits across periods. Their train and review metrics are never reused across cutoffs.
    for _ in list(folds)[1:]:
        for n in nodes.values():
            if "transform" in n:
                tr = n["transform"]
                check(router.resolve(tr["source"], tr["op"]) == tr)
    return nodes, ancestry, router.events


def fingerprint(score, target, n):
    return panel_hash(score.iloc[START:n]), panel_hash(target.iloc[START:n])


def collision(index, marks, label):
    # A signal or exact order clone may only be researched once within each time prefix.
    for kind, value in zip(("signal", "orders"), marks, strict=True):
        if (kind, value) in index:
            return index[kind, value]
    for kind, value in zip(("signal", "orders"), marks, strict=True):
        index[kind, value] = label
    return None
