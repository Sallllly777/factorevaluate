"""5G isolated service client. Three independent draws from each frozen, numerical prompt."""

import sys

sys.path[:0] = ["modules/discovery_v1", "modules/llm_v1"]
import sqlite3
import time
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from grammar_f import Editor, build, tree
from ledger import now
from live_f import balance, fees, hidden, http, measure
from protocol import PRICE, canonical, parse, require, reserve, sha

D = Path(".local/governance_v1")
O = Path("reports/governance_v1")
DB = D / "calls.sqlite3"
V = "5G.1"
CAP = 45
RUN = "governance5G"
PROMPT = """Generate TWO different equity factor formulas to hedge a paused strategy. High score is long. ONLY return JSON with two string fields {"a":"FORMULA_A","b":"FORMULA_B"}. Replace placeholders. a = design a robust, low turnover trend QUALITY factor, account for risk and known diagnostics. b = explore the requested mechanism in priority, avoid repeating a. Mechanisms: 1 price persistence with lag, 2 exhaustion or reversal, 3 downside asymmetry, 4 volatility contraction, 5 trend quality. Input diag: base 20/120 day net bp per day, fee bp per day, base on down/up market days, correlation to market and trend, trend bp per day on base losses, dispersion change %. memory rows: [mechanism, past trials, avg net bp per day vs trend, win fraction]. seed only for diversity. Use only lowercase nested calls. ONLY variable r (daily return). Unary neg(x), abs(x), rank(x) centered cross-sectional rank. Binary add(x,y), sub(x,y), mul(x,y), div(x,y) safe division. Rolling mean(x,n), std(x,n), min(x,n), max(x,n), lag(x,n) n integer 2 to 60. Only windows can be numbers. Do NOT use constants, punctuation operators, ts_ prefixes, sum, sign or sqrt. 2 to 5 nested calls per formula, well balanced parentheses. No prose."""


def wire(p):
    body = build(p)
    require(len(p["diag"]) == 9 and p["priority"] in (1, 2, 3, 4))
    body["messages"][0]["content"] = PROMPT
    body["temperature"] = 0.7
    require(len(canonical(body).encode()) + 256 <= 3000)
    return body


def decode(p, obj):
    require(type(obj) is dict)
    out = {}
    for k in ("a", "b"):
        try:
            f = obj.get(k)
            require(type(f) is str and len(f) < 240)
            f = "".join(f.lower().split())
            require(tree(f) not in [tree(x) for x in out.values()])
            out[k] = f
        except (ValueError, TypeError, SyntaxError, RecursionError):
            continue
    require(out)
    return out


class Calls(Editor):
    build = staticmethod(wire)
    interpret = staticmethod(decode)
    template = V

    def quota(self, role):
        require(role == "replace")
        return CAP


def status(state, **fields):
    s = canonical(dict(state=state, at=now(), **fields))
    (D / "status.json").write_text(s)
    print(s, flush=True)


def jobs():
    data = parse((D / "jobs.json").read_bytes())
    require(len(data) == 15)
    for p in data:
        wire(p)
    return data


def work():
    return [(f"g{i}.R{j}", p) for i, p in enumerate(jobs(), 1) for j in range(3)]


def validate(rows):
    require(len(rows) == CAP == len(set(x["request_id"] for x in rows)))
    result = []
    for (task, p), r in zip(work(), rows, strict=True):
        require(
            r["provider"] == "deepseek"
            and r["run"] == RUN
            and r["task"] == task
            and r["state"] in ("valid", "invalid")
            and r["hash"] == sha([V, wire(p), PRICE])
        )
        result.append(decode(p, r["decision"]) if r["state"] == "valid" else {})
    return result


def audit():
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("pragma integrity_check").fetchone()[0] == "ok")
        rows = [parse(x[0]) for x in db.execute("select receipt from calls order by rowid")]
        proposals = validate(rows)
        bill = fees(rows)
        require(Decimal(bill["tariff_cny"]) <= Decimal(".41"))
        bill.update(
            balance=[parse(x[0]) for x in db.execute("select data from debit")],
            cash_invoice=None,
            calls=len(rows),
            valid=sum(bool(x) for x in proposals),
            formulas=sum(map(len, proposals)),
        )
        return proposals, bill


def execute(book):
    status("waiting_for_key")
    key = hidden()
    start = balance(key)
    require(start[0] >= Decimal(".409"))
    rows = []
    bad = 0
    try:
        for task, p in work():
            r = book.call(RUN, task, p, lambda body: http(key, body))
            rows.append(r)
            require(r["state"] in ("valid", "invalid"))
            bad = 0 if r["state"] == "valid" else bad + 1
            status("running", calls=len(rows), valid=sum(x["state"] == "valid" for x in rows))
            require(bad < 3)
    finally:
        if rows:
            estimate = fees(rows)
            for wait in [3, 8, 18]:
                time.sleep(wait)
                delta = measure(start, balance(key), estimate)
                if delta["matches_tariff"]:
                    break
            with book.db:
                book.db.execute("insert into debit values(?)", (canonical(delta),))
        key = None
    status("finished", calls=len(rows), tariff=estimate["tariff_cny"])


def main():
    h = sha([V, PRICE, parse((O / "design.json").read_bytes()), [wire(x) for x in jobs()]])
    if len(sys.argv) == 1:
        print(h)
        return
    require(sys.argv[1:] == ["--execute", h])
    tok, micro = reserve("replace")
    require(CAP * micro <= 410000)
    with closing(Calls(DB, "deepseek", (CAP, tok * CAP, micro * CAP))) as book:
        book.db.execute("create table if not exists debit(data text)")
        require(book.db.execute("select count(*) from calls").fetchone()[0] == 0)
        print("5G / api.deepseek.com / 45 calls / CNY 0.41")
        execute(book)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as e:
        status("stopped", reason=type(e).__name__)
        sys.exit(1)
