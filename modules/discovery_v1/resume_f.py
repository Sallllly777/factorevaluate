"""5F.1 wire correction after two rejected answers. No extra inferences, no retries."""

import sys

sys.path.insert(0, "modules/llm_v1")
import re
import sqlite3
import time
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from freeze_f import sha as hashfile
from grammar_f import tree
from live_f import (
    ARMS,
    DB,
    PRICE,
    RUN,
    D,
    Editor,
    O,
    balance,
    build,
    canonical,
    fees,
    hidden,
    http,
    job,
    measure,
    parse,
    publish,
    require,
    reserve,
    sha,
    status,
    verified,
)

VERSION = "5F.1-schema2"


def request(p):
    body = build(p)
    msg = body["messages"][0]
    msg["content"] += (
        ' Strict JSON format: {"ideas":[[1,"EXPRESSION_A"],[2,"EXPRESSION_B"]]}. Choose any mechanism numbers and REPLACE both placeholders. Only use functions in the list. In particular NO sqrt, constants, operators like - or +, sign, corr, sum, ts_ prefixes or percentiles. Use at most 4 nested functions.'
    )
    require(len(canonical(body).encode()) + 256 <= 3000)
    return body


def decode(p, ans):
    require(type(ans) is dict)
    rows = ans.get("ideas")
    require(type(rows) is list and len(rows) == 2)
    valid = []
    for row in rows:
        try:
            if type(row) is dict:
                row = [row.get("mechanism", row.get("id")), row.get("formula", row.get("expression"))]
            k, s = row
            require(str(k) in ("1", "2", "3", "4", "5") and type(s) is str)
            f = re.sub(r"\s+", "", s.lower())
            require(tree(f) not in [tree(v[1]) for v in valid])
            valid.append([int(k), f])
        except (ValueError, TypeError, SyntaxError, RecursionError):
            continue
    require(valid)
    return {"ideas": valid}


class Revised(Editor):
    template = VERSION
    build = staticmethod(request)
    interpret = staticmethod(decode)


def saved(db):
    return [parse(x[0]) for x in db.execute("select receipt from calls order by rowid")]


def verify(rows, complete=False):
    require(len(rows) >= 2 and len(rows) <= 47 and len(set(r["request_id"] for r in rows)) == len(rows))
    for k, p, r in zip(ARMS[:2], job(0)[:2], rows[:2], strict=True):
        require(verified(r, k, 0, p) == [])
    require(parse((D / "reply0.json").read_bytes()) == {k: [] for k in ARMS})
    if complete:
        require(len(rows) == 47)
    for j, r in enumerate(rows[2:]):
        i, h = divmod(j, 3)
        p = job(i + 1)[h]
        require(
            r["run"] == RUN
            and r["task"] == f"round{i + 1}.{ARMS[h]}"
            and r["provider"] == "deepseek"
            and r["hash"] == sha([VERSION, request(p), PRICE])
            and r["state"] in ("valid", "invalid")
        )
        if complete:
            ans = decode(p, r["decision"])["ideas"] if r["state"] == "valid" else []
            require(ans == parse((D / f"reply{i + 1}.json").read_bytes())[ARMS[h]])


def audit():
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("pragma integrity_check").fetchone()[0] == "ok")
        rows = saved(db)
        verify(rows, True)
        f = fees(rows)
        require(Decimal(f["tariff_cny"]) <= Decimal(".44"))
        f.update(
            balance=[parse(x[0]) for x in db.execute("select data from debit")],
            cash_invoice=None,
            calls=len(rows),
        )
        return f


def execute(book):
    prior = saved(book.db)
    verify(prior)
    require(len(prior) == 2)
    status("waiting_for_key")
    key = hidden()
    start = balance(key)
    require(start[0] >= Decimal(".41"))
    rows = []
    bad = 0
    try:
        for i in range(1, 16):
            ans = {}
            for k, p in zip(ARMS, job(i), strict=True):
                r = book.call(RUN, f"round{i}.{k}", p, lambda body: http(key, body))
                rows.append(r)
                require(r["state"] in ("valid", "invalid"))
                ans[k] = r["decision"]["ideas"] if r["state"] == "valid" else []
                bad = 0 if ans[k] else bad + 1
                status(
                    "running",
                    calls=len(rows) + 2,
                    valid=sum(u["state"] == "valid" for u in rows),
                    formulas=sum(len(u["decision"].get("ideas", [])) for u in rows),
                )
                if bad >= 3:
                    raise ValueError("schema")
            publish(D / f"reply{i}.json", ans)
    finally:
        if rows:
            estimate = fees(rows)
            for wait in [4, 10, 20]:
                time.sleep(wait)
                delta = measure(start, balance(key), estimate)
                if delta["matches_tariff"]:
                    break
            with book.db:
                book.db.execute("insert into debit values(?)", (canonical(delta),))
        key = None
    status("finished", calls=2 + len(rows), tariff=fees(prior + rows)["tariff_cny"])


if __name__ == "__main__":
    try:
        design = dict(
            reason="first two invalid; round zero all use anchor; retain both expenses. Remaining 15 rounds with explicit schema and independent tree validation.",
            client=hashfile(Path(__file__)),
            parent=hashfile(O / "design.json"),
            limit=47,
        )
        publish(O / "amendment.json", design)
        h = sha([design, PRICE, request(job(1)[2])])
        tok, micro = reserve("replace")
        require(micro * 47 <= 440000)
        if len(sys.argv) == 1:
            print(h)
        else:
            require(sys.argv[1:] == ["--execute", h])
            with closing(Revised(DB, "deepseek", (47, tok * 47, micro * 47))) as book:
                print("5F / api.deepseek.com / 45 remaining / total CNY 0.44")
                execute(book)
    except (Exception, KeyboardInterrupt) as exc:
        status("stopped", reason=type(exc).__name__)
        sys.exit(1)
