"""Formulas are typed trees. No text generation is ever executed."""

import ast
import re
from pathlib import Path

from ledger import Book
from protocol import MODEL, canonical, require

D = Path(".local/discovery_v1")
O = Path("reports/discovery_v1")
DB = D / "flash.sqlite3"
ARMS = ["plain", "diag", "evolve"]
V = "5F.1"
RUN = "research5F"


def tree(s):
    require(type(s) is str and 1 <= len(s) <= 160 and re.fullmatch("[a-z0-9(), ]+", s))

    def visit(n, depth):
        require(depth <= 7)
        if isinstance(n, ast.Name):
            require(n.id == "r")
            return "r"
        require(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords)
        op = n.func.id
        if op in ("neg", "abs", "rank"):
            require(len(n.args) == 1)
            return (op, visit(n.args[0], depth + 1))
        require(len(n.args) == 2)
        x, y = n.args
        if op in ("add", "sub", "mul", "div"):
            return (op, visit(x, depth + 1), visit(y, depth + 1))
        require(
            op in ("mean", "std", "lag", "min", "max")
            and isinstance(y, ast.Constant)
            and type(y.value) is int
            and 2 <= y.value <= 60
        )
        return (op, visit(x, depth + 1), y.value)

    t = visit(ast.parse(s.strip(), mode="eval").body, 0)
    require(t != "r")
    return t


def parse_answer(p, ans):
    require(
        type(ans) is dict
        and set(ans) == {"ideas"}
        and type(ans["ideas"]) is list
        and len(ans["ideas"]) == 2
    )
    trees = []
    for row in ans["ideas"]:
        require(type(row) is list and len(row) == 2 and type(row[0]) is int and 1 <= row[0] <= 5)
        trees.append(tree(row[1]))
    require(trees[0] != trees[1])
    return ans


MSG = """Invent two structurally different price-only equity factors for a paused strategy. High score is long. Both must hedge failure, be tradable with slow turnover, compete with trend, and avoid simply copying medium term momentum. Return JSON only, key ideas, value exactly two arrays. Each array is [mechanism_integer,formula_string]. Mechanisms: 1 trend persistence, 2 exhaustion/rebound, 3 downside asymmetry, 4 volatility contraction, 5 trend quality. Use lowercase nested calls, only leaf r (daily return). Unary neg(x),abs(x),rank(x) centered cross-sectional rank. Binary add(x,y),sub(x,y),mul(x,y),div(x,y) safe division. Rolling mean(x,n),std(x,n),min(x,n),max(x,n),lag(x,n), n integer 2..60. No other numbers, words or infix symbols. Max 6 levels and 140 characters. Favor robust ratios and ranks. Include at least two operators per formula. seed is a diversity hint. diag if present: base last 20 and 120 net bp/day, cost bp/day, signal-day down-market and up-market conditional base bp/day, base correlation with market and trend, trend net bp/day on base losses, change in cross-sectional dispersion percent. Infer the failure mechanism and design against it. memory if present: each row [mechanism,prior trials,mean realized bp/day vs trend,win fraction]. Exploit best evidence for one slot and explore a different mechanism in the other. priority if nonzero is preferred mechanism."""


def build(p):
    require(set(p) == {"role", "seed", "diag", "memory", "priority"} and p["role"] == "replace")
    require(
        type(p["seed"]) is int
        and 0 <= p["seed"] <= 99
        and type(p["priority"]) is int
        and 0 <= p["priority"] <= 5
    )
    require(
        type(p["diag"]) is list
        and len(p["diag"]) in (0, 9)
        and type(p["memory"]) is list
        and len(p["memory"]) <= 5
    )
    for row in p["memory"]:
        require(type(row) is list and len(row) == 4)
    require(
        all(
            type(x) in (int, float) and abs(x) < 10000 for row in [p["diag"], *p["memory"]] for x in row
        )
    )
    body = dict(
        model=MODEL,
        temperature=0.35,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
        stream=False,
        max_tokens=384,
        messages=[
            dict(role="system", content=MSG),
            dict(role="user", content=canonical({k: v for k, v in p.items() if k != "role"})),
        ],
    )
    require(len(canonical(body).encode()) + 256 <= 3000)
    return body


class Editor(Book):
    build = staticmethod(build)
    interpret = staticmethod(parse_answer)
    template = V

    def quota(self, role):
        require(role == "replace")
        return 48
