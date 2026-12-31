"""Version 2: encode a conditional route as five digits or choose a legal template."""

from pathlib import Path

import wire_d2 as full
from ledger import Book
from protocol import MODEL, canonical, require

VERSION = "5D.2.2"
RUN = "paths-d2-2"
ROOT = Path(".local/paths_v1/round2")
DB = ROOT / "calls.sqlite3"
CAP = 36
SYSTEM = """Design a research path to improve net factor returns. Reply JSON only {"id":23451}. Use five digits: parent row (1-based), edit, next edit on success, alternate parent on failure, alternate edit. Or id 1..6 selects that options row. Parents: root, edits used, issue (1 risk,2 drawdown,3 cost,4 weak,5 fading,6 ok), train edge, recent edge, extra turnover, risk, prior, suggested edit, utility. Edits 1 neutralize,2 smooth5,3 smooth15,4 invert,5 half-neutral,6 reversal mix,7 innovation,8 liquidity. History by edit: settled count and utility. Avoid repeated edits and diversify roots."""


def options(p):
    parents = p["parents"]
    result = []
    for i, row in enumerate(parents):
        first = row[8]
        follow = next(x for x in [2, 5, 8, 3, 1, 7] if x not in row[1] + [first])
        other = next(j for j in range(1, len(parents)) if j != i)
        result.append([i + 1, first, follow, other + 1, parents[other][8]])
    return result


def build(p):
    require(type(p) is dict and p["role"] == "allocate" and len(p["parents"]) == 6)
    full.build(dict(p, role="replace"))
    msg = canonical(dict(parents=p["parents"], history=p["history"], options=options(p)))
    body = dict(
        model=MODEL,
        temperature=0,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
        stream=False,
        max_tokens=256,
        messages=[dict(role="system", content=SYSTEM), dict(role="user", content=msg)],
    )
    require(len(canonical(body).encode()) + 128 <= 2000)
    return body


def decode(p, obj):
    require(type(obj) is dict and set(obj) == {"id"} and type(obj["id"]) is int)
    n = obj["id"]
    require(1 <= n <= 6 or 10000 <= n <= 69999)
    a, b, c, d, e = options(p)[n - 1] if n <= 6 else map(int, str(n))
    return full.interpret(p, {"try": [a, b], "continue": c, "switch": [d, e]})


def interpret(p, obj):
    decode(p, obj)
    return obj


class Editor(Book):
    template = VERSION
    build = staticmethod(build)
    interpret = staticmethod(interpret)

    def quota(self, role):
        require(role == "allocate")
        return CAP
