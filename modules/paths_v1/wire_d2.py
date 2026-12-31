"""Numeric, closed research grammar. No text or market identifiers in jobs."""

from pathlib import Path

from ledger import Book
from protocol import MODEL, canonical, require

VERSION = "5D.2.1"
CAP = 36
ROOT = Path(".local/paths_v1/round1")
DB = ROOT / "calls.sqlite3"
RUN = "paths-d2-1"
SYSTEM = """Design two new factor research steps for out-of-sample portfolio gain after costs. Parents are one-based rows [anonymous root id, existing edit IDs, issue, train edge bp/day, recent edge, extra turn %, style exposure increase, past root utility, best local edit ID, predicted utility]. Issue 1 exposure,2 drawdown,3 turnover,4 weak,5 decay,6 healthy. Edits: 1 neutralize styles,2 smooth5,3 smooth15,4 reverse sign,5 partial neutralize,6 blend reversal,7 subtract rolling mean,8 liquidity weight. History rows by edit ID [settled cases, recent utility]. Utility combines portfolio and parent lift. Reply JSON only {"try":[parent,edit],"continue":edit,"switch":[parent,edit]}. All IDs integers. Choose your own repair then a different follow-up edit on its result if promising. On failure or depth 3 the switch branch uses another root. Do not repeat edits in one chain. Parent 1 is already in this period's slate. Diversify across at least two roots. Avoid high turnover and negative experience. No trade instructions."""


def numbers(row, n):
    require(
        type(row) is list
        and len(row) == n
        and all(type(x) in (int, float) and abs(x) < 10000 for x in row)
    )


def ident(x, n):
    require(type(x) is int and 1 <= x <= n)


def build(p):
    require(type(p) is dict and set(p) == {"role", "parents", "history"} and p["role"] == "replace")
    parents = p["parents"]
    require(type(parents) is list and 2 <= len(parents) <= 6)
    for a in parents:
        require(type(a) is list and len(a) == 10)
        ident(a[0], 11)
        ident(a[2], 6)
        ident(a[8], 8)
        require(type(a[1]) is list and len(a[1]) <= 2)
        for x in a[1]:
            ident(x, 8)
        numbers(a[3:8] + a[9:], 6)
    require(type(p["history"]) is list and len(p["history"]) == 8)
    for r in p["history"]:
        numbers(r, 2)
    body = dict(
        model=MODEL,
        thinking={"type": "disabled"},
        temperature=0,
        stream=False,
        max_tokens=384,
        response_format={"type": "json_object"},
        messages=[
            dict(role="system", content=SYSTEM),
            dict(role="user", content=canonical(dict(parents=parents, history=p["history"]))),
        ],
    )
    require(len(canonical(body).encode()) + 192 <= 3000)
    return body


def interpret(p, o):
    require(type(o) is dict and set(o) == {"try", "continue", "switch"})
    for name in ("try", "switch"):
        numbers(o[name], 2)
        ident(o[name][0], len(p["parents"]))
        ident(o[name][1], 8)
    ident(o["continue"], 8)
    return o


class Editor(Book):
    template = VERSION
    build = staticmethod(build)
    interpret = staticmethod(interpret)

    def quota(self, role):
        require(role == "replace")
        return CAP
