"""5C.3: replace one connected subtree, never accept executable source."""

import random
from collections import Counter

from ledger import Book
from protocol import MODEL, canonical, require, sha

UNARY = ("neg", "abs", "cs_rank")
WINDOW = ("ts_mean", "ts_std", "ts_decay_linear", "ts_rank", "ts_zscore", "delta")
BINARY = ("sub", "mul", "safe_div", "add")
FIELD = ("returns", "turnover", "intraday_return", "overnight_return")
WINDOWS = (5, 10, 20, 40)
ALLOW = set(UNARY + WINDOW + BINARY + ("ts_sum", "ts_corr", "log", "delay"))
LEAVES = set(FIELD + ("amount", "volume", "log_volume", "close_at_lower"))
# First grammar edits only non-price trees to preserve signal-date price semantics.
ELIGIBLE = {"V", "CN06", "CN07", "CN08", "CN11", "CORD20", "CN02", "AMT5_60", "CN01", "WVMA60", "CN09"}
VERSION = "5C.3-ast1"


def compact(tree):
    if type(tree) in (int, float):
        return tree
    if "field" in tree:
        return tree["field"]
    require(tree["version"] == 1)
    return [tree["op"], *[compact(x) for x in tree["args"]]]


def paths(tree):
    nodes = {}

    def walk(q, path):
        if type(q) in (float, int):
            require(0 <= q <= 60)
            return
        if type(q) is str:
            require(q in LEAVES)
            return
        require(type(q) is list and q[0] in ALLOW and 2 <= len(q) <= 4)
        nodes["N" + str(len(nodes))] = (path, q)
        for i, z in enumerate(q[1:]):
            walk(z, path + [i])

    walk(tree, [])
    return nodes


def at(tree, path):
    for i in path:
        tree = tree["args"][i]
    return tree


def build(p):
    if p.get("encoding") == "flat2":
        body = build({k: v for k, v in p.items() if k != "encoding"})
        body["messages"][0]["content"] = (
            "Design one robust edit of this equity factor to increase its net return vs a basket. "
            "tree is a prefix array. nodes maps node ID to path and op. stats are training daily bp gains of a related template vs basket and parent, then turnover. memory if given contains subsequent validation bp gains, ordered in time. "
            "Select ANY listed node; X is that node, A is its first input. Use one rolling transformation T(source,days), optionally combine with X. "
            'Reply ONLY with a flat JSON object matching this EXACT format: {"node":"N0","source":"X","transform":"ts_mean","days":10,"combine":"direct"}. '
            "Choose each value independently. node: one ID in nodes. source: X, A, returns, intraday_return, overnight_return or turnover. "
            "transform: ts_mean, ts_decay_linear, ts_rank, ts_zscore, ts_std or delta. days: integer 5,10,20,40. "
            "combine: direct (use T alone, source must be X or A), mul (X times T), sub (X minus T), safe_div (X divided by T), rank_spread (rank of X minus T, use ts_rank for T). "
            "Do not copy the example. Stay within 80 days total history. No explanation."
        )
        require(len(canonical(body).encode()) + 256 <= 4000)
        return body
    require(set(p) == {"role", "tree", "nodes", "history", "stats", "memory"} and p["role"] == "edit")
    members = paths(p["tree"])
    require(p["nodes"] == {k: [v[0], v[1][0]] for k, v in members.items()})
    require(type(p["history"]) is int and 0 <= p["history"] <= 80)
    require(len(p["stats"]) == 3 and len(p["memory"]) in (0, 3))
    require(all(type(v) in (int, float) and abs(v) < 10000 for v in p["stats"] + p["memory"]))
    msg = (
        "You edit a cross-sectional equity factor (high predicts next-day outperformance). Invent ONE testable alteration for robustness and net value over an existing basket. Avoid equivalent ranks and redundant operations. "
        "tree is nested prefix notation; nodes maps each ID to [zero-based path,operator]. history is current total lookback; stats = [training net improvement in bp/day of best related template vs basket, vs original parent, traded notional]. memory = that template's net gains in three later settled windows, oldest first, or [] if hidden. "
        "Return only a JSON object with exactly keys node and expr. Pick any listed node. Replace just that subtree with a nested prefix array. X denotes old subtree at selected node, A or B its first or second NON-SCALAR input respectively. Include X or A or B. No arbitrary identifiers. "
        "Leaves also allowed: returns,turnover,intraday_return,overnight_return. Unary [neg|abs|cs_rank,x]; rolling [ts_mean|ts_std|ts_decay_linear|ts_rank|ts_zscore|delta,x,w], integer w in 5,10,20,40. Binary [sub|mul|safe_div|add,x,y]. add/sub require same units. Use 1-3 operators, at most two new layers and 80 total lookback. No constant operands. "
        'Example syntax only: {"node":"N0","expr":["sub","X",["cs_rank","turnover"]]}. Prefer a distinct economically meaningful mechanism appropriate to this signal. No rationale.'
    )
    body = dict(
        model=MODEL,
        messages=[dict(role="system", content=msg), dict(role="user", content=canonical(p))],
        stream=False,
        max_tokens=768,
        temperature=0.3,
        response_format={"type": "json_object"},
        thinking={"type": "disabled"},
    )
    require(len(canonical(body).encode()) + 256 <= 4000)
    return body


def interpret(p, ans):
    if p.get("encoding") == "flat2" and type(ans) is dict and "expr" not in ans:
        require(set(ans) == {"node", "source", "transform", "days", "combine"})
        z = ans["source"]
        require(
            z in ("X", "A", *FIELD)
            and ans["transform"] in WINDOW
            and type(ans["days"]) is int
            and ans["days"] in WINDOWS
        )
        v = [ans["transform"], z, ans["days"]]
        op = ans["combine"]
        if op == "direct":
            require(z in ("X", "A"))
        elif op == "rank_spread":
            require(v[0] == "ts_rank")
            v = ["sub", ["cs_rank", "X"], v]
        else:
            require(op in ("mul", "sub", "safe_div"))
            v = [op, "X", v]
        ans = dict(node=ans["node"], expr=v)
    require(type(ans) is dict and set(ans) == {"node", "expr"})
    members = paths(p["tree"])
    require(type(ans["node"]) is str and ans["node"] in members)
    q = members[ans["node"]][1]
    refs = {"X"} | {k for i, k in enumerate(("A", "B"), 1) if i < len(q) and type(q[i]) in (str, list)}
    ops = []
    leaves = []

    def check(z, d):
        if type(z) is str:
            require(z in refs or z in FIELD)
            leaves.append(z)
            return
        require(d <= 2 and type(z) is list and len(z) in (2, 3))
        op = z[0]
        ops.append(op)
        if op in UNARY:
            require(len(z) == 2)
        elif op in WINDOW:
            require(len(z) == 3 and type(z[2]) is int and z[2] in WINDOWS)
        else:
            require(op in BINARY and len(z) == 3)
            check(z[2], d + 1)
        check(z[1], d + 1)

    check(ans["expr"], 1)
    require(1 <= len(ops) <= 3 and refs.intersection(leaves))
    return ans


def assemble(lib, parent, p, ans):
    require(compact(parent["tree"]) == p["tree"])
    interpret(p, ans)
    path, _ = paths(p["tree"])[ans["node"]]
    src = at(parent["tree"], path)

    def substitute(z):
        if z == "X":
            return src
        if z in ("A", "B"):
            return src["args"][0 if z == "A" else 1]
        if type(z) is str:
            return {"field": z}
        if type(z) is int:
            return z
        return dict(op=z[0], version=1, args=[substitute(a) for a in z[1:]])

    edit = dict(path=path, value=substitute(ans["expr"]))
    plan = lib.assemble(parent["id"], [edit])
    require(not plan.stateful and plan.root.history <= 80 and plan.root.digest != parent["id"])
    return plan, edit


class Editor(Book):
    build = staticmethod(build)
    interpret = staticmethod(interpret)
    template = VERSION

    def quota(self, role):
        require(role == "edit")
        return 48


def generators(p, index):
    rng = random.Random(53000 + index)
    seq = [
        ["ts_decay_linear", "X", 5],
        ["ts_mean", "X", 10],
        ["sub", "X", ["cs_rank", "turnover"]],
        ["mul", "X", ["ts_rank", "turnover", 10]],
        ["ts_rank", "X", 10],
        ["sub", "X", ["ts_rank", "returns", 5]],
    ]
    rule = dict(node="N0", expr=seq[index % len(seq)])
    node = rng.choice(list(p["nodes"]))
    expr = rng.choice(
        [
            [rng.choice(WINDOW), "X", rng.choice((5, 10, 20))],
            ["mul", "X", ["ts_rank", rng.choice(FIELD), 10]],
            ["sub", ["cs_rank", "X"], ["ts_rank", rng.choice(FIELD), 5]],
            ["neg", "X"],
        ]
    )
    return {"G0": rule, "G1": dict(node=node, expr=expr)}


def jobs():
    from fe_memory.base import check, digest, read, seal
    from selection53 import ROOT, source

    folds, pool = source()
    baseline = read(ROOT / "base.json")
    usage = Counter()
    tasks = []
    records = {}
    for i, t in enumerate(folds):
        rows = read(ROOT / "audit" / (t + ".json"))
        eligible = [r for r in rows if r["seat"] in ELIGIBLE]
        r = min(eligible, key=lambda x: (usage[x["seat"]], -x["anchor_gain"], x["id"]))
        usage[r["seat"]] += 1
        tree = compact(r["parent"]["tree"])

        def history(q):
            if type(q) is not list:
                return 0
            cost = q[-1] if q[0] in WINDOW + ("delay", "ts_sum", "ts_corr") else 0
            return cost + max(history(a) for a in q[1:])

        nodes = {k: [v[0], v[1][0]] for k, v in paths(tree).items()}
        p = dict(
            role="edit",
            tree=tree,
            nodes=nodes,
            history=history(tree),
            stats=[round(r[k], 6) for k in ("anchor_gain", "parent_gain", "traded")],
            memory=[],
        )
        variants = {"L2": p, "L2M": dict(p, memory=[round(x, 6) for x in r["audit"]["blocks"]])}
        for arm in ("L2", "L2M") if i % 2 == 0 else ("L2M", "L2"):
            build(variants[arm])
            tasks.append(dict(task=t + "." + arm, packet=variants[arm]))
        controls = generators(p, i)
        for a in controls.values():
            interpret(p, a)
        records[t] = dict(seed=r["parent"], template=r["id"], controls=controls)
    check(len(tasks) == 48)
    seal(
        ROOT / "experiment.json",
        dict(baseline=digest(baseline), tasks=sha(tasks), parents=records, version=VERSION),
    )
    seal(ROOT / "jobs.json", tasks)
    print(usage, sha(tasks))
