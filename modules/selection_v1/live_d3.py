"""Isolated TTY client. Numeric packets only. No access to market panel required."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("modules/llm_v1").resolve()))
import argparse
import sqlite3
import time
from contextlib import closing
from decimal import Decimal

from ledger import now
from live52 import fees, hidden, http, measure
from protocol import PRICE, canonical, parse, require, reserve, sha
from protocol_d3 import (
    CAP,
    DB,
    ROOT,
    RUN,
    VERSION,
    Editor,
    build,
    gate,
    interpret,
    permutations,
    probes,
)


def status(state, **kw):
    line = canonical(dict(state=state, at=now(), **kw))
    (ROOT / "status.json").write_text(line, encoding="utf8")
    print(line, flush=True)


def balance(key):
    code, data = http(key)
    if code != 200:
        status("balance_denied", http=code)
        raise PermissionError()
    info = parse(data)
    require(info["is_available"] is True)
    (row,) = [b for b in info["balance_infos"] if b["currency"] == "CNY"]
    a = tuple(Decimal(row[k]) for k in ("total_balance", "granted_balance", "topped_up_balance"))
    require(all(x.is_finite() and x >= 0 for x in a) and a[0] == a[1] + a[2])
    return a


def jobs():
    p = parse((ROOT / "jobs.json").read_bytes())
    require(len(p) == CAP and p[:6] == probes())
    for v in p:
        build(v)
    for i in range(36):
        a, b = p[6 + i * 2 : 8 + i * 2]
        require([x[1:] for x in b["rows"]] == [x[1:] for x in a["rows"][1:] + a["rows"][:1]])
    return p


def verify(r, i, p):
    require(r["task"] == f"pick{i}.V" and r["run"] == RUN and r["provider"] == "deepseek")
    require(r["state"] in ("valid", "invalid") and r["hash"] == sha([VERSION, build(p), PRICE]))
    if r["state"] == "valid":
        return interpret(p, r["decision"])["id"]
    return None


def stop(ids):
    n = len(ids)
    if n >= 2 and ids[-2:] == [None, None]:
        return "invalid"
    if n == 6 and not gate(ids):
        return "probe_failure"
    if n >= 12 and len(set(ids[-6:])) == 1:
        return "constant_id"
    if n >= 18 and n % 2 == 0:
        recent = ids[-12:]
        if all(j == k for j, k in zip(recent[::2], recent[1::2], strict=True)):
            return "position_bias"
    return "completed" if n == CAP else None


def results():
    p = jobs()
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("pragma integrity_check").fetchone()[0] == "ok")
        rows = [parse(x[0]) for x in db.execute("select receipt from calls order by rowid")]
        delta = [parse(x[0]) for x in db.execute("select data from debit")]
        ids = []
        for i, r in enumerate(rows):
            require(not stop(ids))
            ids.append(verify(r, i, p[i]))
        require(bool(stop(ids)) and len(set(r["request_id"] for r in rows)) == len(rows))
        bill = fees(rows)
        require(Decimal(bill["tariff_cny"]) <= Decimal(".48"))
        bill.update(balance_delta=delta, cash_paid_cny=None, gate=gate(ids[:6]), stop=stop(ids))
        return ids, bill


def decoded(ids, i):
    values = ids[6 + i * 2 : 8 + i * 2]
    selected = [o[x - 1] + 1 if x else None for x, o in zip(values, permutations(i), strict=False)]
    return selected[0] if len(selected) == 2 and selected[0] == selected[1] else None


def execute(book, p):
    status("waiting_for_local_input")
    key = hidden()
    rows = []
    try:
        start = balance(key)
        require(start[0] * 1000000 >= CAP * reserve("allocate")[1])
        ids = []
        for i, v in enumerate(p):
            r = book.call(RUN, f"pick{i}.V", v, lambda body: http(key, body))
            rows.append(r)
            ids.append(verify(r, i, v))
            status("received", n=len(rows), valid=ids[-1] is not None)
            reason = stop(ids)
            if reason:
                break
    finally:
        if rows:
            status("checking_balance", n=len(rows))
            estimate = fees(rows)
            for wait in (3, 7, 15, 25):
                time.sleep(wait)
                delta = measure(start, balance(key), estimate)
                if delta["matches_tariff"]:
                    break
            with book.db:
                book.db.execute("insert into debit values(?)", (canonical(delta),))
        key = None
    status("finished", n=len(rows), reason=reason, tariff=estimate["tariff_cny"])


def main():
    p = jobs()
    tokens, cny = reserve("allocate")
    require(CAP * cny <= 480000)
    h = sha([VERSION, RUN, PRICE, parse((ROOT / "design.json").read_bytes()), [build(x) for x in p]])
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--execute")
    args = parser.parse_args()
    if not args.execute:
        print("preview", h, CAP * cny)
        return
    require(args.execute == h)
    with closing(Editor(DB, "deepseek", (CAP, tokens * CAP, cny * CAP))) as book:
        book.db.execute("create table if not exists debit(data text)")
        require(book.db.execute("select count(*) from calls").fetchone()[0] == 0)
        print("5D.3 | api.deepseek.com | 6 checks + 36 pairs | CNY 0.48", flush=True)
        execute(book, p)


if __name__ == "__main__":
    try:
        main()
    except PermissionError:
        sys.exit("Balance unavailable")
    except (Exception, KeyboardInterrupt) as error:
        status("stopped", kind=type(error).__name__)
        sys.exit("Stopped without retry")
