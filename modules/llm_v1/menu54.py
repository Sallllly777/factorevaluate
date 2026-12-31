"""Closed set of permitted action IDs (no model code)."""

from grammar53 import compact, paths
from grammar53 import interpret as legal
from ledger import Book
from protocol import MODEL, canonical, require, sha

VERSION = "5C.3b-menu1"
ARMS = ("Old", "New", "Fix")


def answer(action):
    return dict(node=action[0], expr=action[1])


def interpret(p, ans):
    require(
        type(ans) is dict
        and set(ans) == {"id"}
        and type(ans["id"]) is int
        and 1 <= ans["id"] <= len(p["options"])
    )
    return ans


def build(p):
    require(set(p) == {"role", "tree", "stats", "defect", "options"} and p["role"] == "replace")
    paths(p["tree"])
    require(len(p["stats"]) == 4 and len(p["defect"]) in (0, 8))
    require(all(type(z) in (float, int) and abs(z) < 10000 for z in p["stats"] + p["defect"]))
    require(1 <= len(p["options"]) <= 22)
    for x in p["options"]:
        require(type(x) is list and len(x) == 2)
        legal(p, answer(x))
    msg = (
        'Choose ONE structural edit maximizing daily net gain over an equity basket. Higher factor predicts outperformance. Tree uses prefix arrays. Options in ONE-BASED order are [node, replacement]. Operator nodes are numbered preorder N0=root, then N1 etc. X is old subtree, A its first input. Stats: parent net bp/day, gain vs basket, last 120 day gain, traded fraction. Optional defect: basket net bp/day, basket mean on its worst quintile days, parent improvement then, basket cost bp/day, parent extra cost, changes in absolute industry, volatility and beta exposures. When available address weak downside protection, cost or risk while retaining edge. Avoid rank-equivalent edits. Reply JSON only with key "id" and one integer from 1 through '
        + str(len(p["options"]))
        + "."
    )
    body = dict(
        model=MODEL,
        messages=[
            dict(role="system", content=msg),
            dict(role="user", content=canonical({k: v for k, v in p.items() if k != "role"})),
        ],
        stream=False,
        max_tokens=384,
        temperature=0,
        response_format={"type": "json_object"},
        thinking={"type": "disabled"},
    )
    require(len(canonical(body).encode()) + 256 <= 3000)
    return body


class Editor(Book):
    template = VERSION
    build = staticmethod(build)
    interpret = staticmethod(interpret)

    def quota(self, role):
        require(role == "replace")
        return 72


def menu(lib, s):
    from evolve53 import make

    tree = compact(s["tree"])
    nodes = list(paths(tree))
    pool = []
    seen = set()
    for expr in (
        ["ts_decay_linear", "X", 5],
        ["ts_mean", "X", 10],
        ["ts_rank", "X", 20],
        ["ts_zscore", "X", 10],
        ["mul", "X", ["ts_rank", "turnover", 10]],
        ["safe_div", "X", ["ts_std", "returns", 20]],
        ["sub", ["cs_rank", "X"], ["ts_rank", "overnight_return", 5]],
        ["mul", "X", ["ts_rank", "intraday_return", 10]],
        ["ts_decay_linear", "A", 10],
        ["sub", "X", ["ts_mean", "X", 20]],
        ["delta", "X", 5],
        ["mul", "X", ["ts_rank", "returns", 5]],
    ):
        for n in dict.fromkeys([nodes[0], nodes[-1]]):
            a = [n, expr]
            try:
                child = make(lib, s, dict(tree=tree), answer(a))
            except (ValueError, TypeError, KeyError, IndexError):
                continue
            if child["id"] not in seen:
                pool.append(a)
                seen.add(child["id"])
            if len(pool) >= 22:
                break
        if len(pool) >= 22:
            break
    require(len(pool) >= 3)
    return tree, pool


def prepare(sample=None):
    from fe_memory.base import digest, inputs, read, seal
    from parents54 import ROOT

    from factor_evolution.library.registry import Library
    from factor_evolution.search.generations.edits import register

    data, _, _ = sample or inputs()
    exp = read(ROOT / "parents.json")
    menus = {}
    jobs = []
    with Library(":memory:", data["task"]) as lib:
        for k, s in exp["seeds"].items():
            require(register(lib, k, s["tree"], s["family"], "seed/" + k, "rolling") == s["id"])
            menus[k] = menu(lib, s)
        lib.audit()
    for i, (t, r) in enumerate(exp["ranks"].items()):
        j = i % 3
        for arm in ARMS[j:] + ARMS[:j]:
            k = r["old" if arm == "Old" else "new"]
            stats = r["stats"][k]
            tree, options = menus[k]
            p = dict(
                role="replace",
                tree=tree,
                stats=stats["stats"],
                defect=stats["defect"] if arm == "Fix" else [],
                options=options,
            )
            build(p)
            jobs.append(dict(task=t + "." + arm, packet=p))
    require(len(jobs) == 72)
    seal(ROOT / "jobs.json", jobs)
    seal(
        ROOT / "design.json",
        dict(
            parents=digest(exp),
            jobs=sha(jobs),
            version=VERSION,
            arms=list(ARMS),
            rule="root first legal 5-day decay",
            weights=[0, 0.25, 0.5, 1],
            stop_sigma=1,
            promotion_sigma=1,
            lag=2,
        ),
    )
    print(sha(jobs), max(len(canonical(build(x["packet"]))) for x in jobs))
