"""One versioned numeric edit per child. Formula and score identities are separate."""

from ...library.models import subtree
from ...library.portfolios import plan_id, recipe


def register(lib, alias, tree, family, key, reason, parents=(), path=()):
    lib.register(
        request_id=key,
        alias=alias,
        family=family,
        formula=tree,
        origin="rule",
        policy="cn-three@1",
        reason=reason,
        parents=parents,
        path=path,
        edit="parameter" if parents else "seed",
    )
    return lib.resolve(alias)


def parent(lib, seed):
    alias = seed["alias"]
    tree = lib.task.compile(seed["formula"]).root.tree()
    uid = register(lib, alias, tree, seed["family"], "seed/" + alias, "rolling")
    if uid != seed["id"] or uid != seed["plan"]["inputs"][1]:
        raise ValueError("Parent identity")
    return {
        "alias": alias,
        "family": seed["family"],
        "id": uid,
        "formula": tree,
        "history": seed["history"],
        "plan": seed["plan"],
        "plan_id": seed["plan_id"],
        "depth": 0,
        "origin": None,
    }


def action(cfg, p, g):
    if g not in (1, 2, 3):
        raise ValueError("Invalid round")
    path, initial, first, last, reason = cfg["actions"][p["alias"]]
    if g == 2:
        path = None
        reason = "十日线性衰减，检验节费能否抵消预测衰减"
    new = cfg["second_decay"] if g == 2 else first if g == 1 else last
    old = p["plan"]["window"] if path is None else subtree(p["formula"], path)
    if (
        type(old) is not int
        or type(new) is not int
        or not 1 <= new <= 60
        or (g == 1 and initial != old)
    ):
        raise ValueError("Invalid numeric edit")
    return {
        "version": cfg["version"],
        "layer": "decay" if path is None else "formula",
        "path": path,
        "old": old,
        "new": new,
        "hypothesis": reason,
    }


def mutate(lib, p, a, request, cfg):
    path = a["path"]
    w = p["plan"]["window"]
    tree = p["formula"]
    uid = p["id"]
    history = p["history"]
    if a["old"] == a["new"]:
        raise ValueError("No change")
    if path is None:
        if a["old"] != w:
            raise ValueError("Wrong base window")
        w = a["new"]
    else:
        if subtree(tree, path) != a["old"]:
            raise ValueError("Wrong base formula")
        compiled = lib.assemble(uid, [{"path": path, "value": a["new"]}])
        tree = compiled.root.tree()
        history = compiled.root.history
        uid = compiled.root.digest
        if (
            register(
                lib,
                p["alias"] + "-" + uid[:20],
                tree,
                p["family"],
                request,
                a["hypothesis"],
                [p["id"]],
                path,
            )
            != uid
        ):
            raise ValueError("Registration drift")
    if history + w - 1 > cfg["max_history"]:
        raise ValueError("History overflow")
    plan = recipe([p["plan"]["inputs"][0], uid], window=w)
    return {
        "alias": p["alias"],
        "family": p["family"],
        "id": uid,
        "formula": tree,
        "history": history,
        "plan": plan,
        "plan_id": plan_id(plan),
        "depth": p["depth"] + 1,
        "origin": p["plan_id"],
    }
