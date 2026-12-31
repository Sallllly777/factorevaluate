"""Single authorized paired 48-request run. No key files. Precommitted numeric inputs only."""

import sys

sys.path.insert(0, "modules/llm_v1")
import sqlite3
import time
from contextlib import closing
from decimal import Decimal

from grammar_f import ARMS, DB, RUN, D, Editor, O, V, build, parse_answer
from ledger import now
from live52 import fees, hidden, http, measure
from protocol import PRICE, canonical, parse, require, reserve, sha


def publish(p, x):
    b = canonical(x)
    if p.exists():
        require(p.read_text() == b)
    else:
        tmp = p.with_suffix(".temp")
        tmp.write_text(b)
        tmp.replace(p)


def status(s, **kw):
    data = canonical(dict(state=s, time=now(), **kw))
    (D / "status.json").write_text(data)
    print(data, flush=True)


def balance(key):
    code, raw = http(key)
    if code != 200:
        raise PermissionError(code)
    info = parse(raw)
    require(info["is_available"])
    (r,) = [r for r in info["balance_infos"] if r["currency"] == "CNY"]
    v = [Decimal(r[k]) for k in ["total_balance", "granted_balance", "topped_up_balance"]]
    require(min(v) >= 0 and v[0] == v[1] + v[2])
    return v


def job(i):
    p = D / f"job{i}.json"
    for _ in range(450):
        if p.exists():
            break
        time.sleep(0.4)
    rows = parse(p.read_bytes())
    require(len(rows) == 3)
    for row in rows:
        build(row)
    require(rows[0]["diag"] == [] and rows[1]["diag"] == rows[2]["diag"] and len(rows[1]["diag"]) == 9)
    return rows


def verified(r, k, i, p):
    require(
        r["run"] == RUN
        and r["provider"] == "deepseek"
        and r["task"] == f"round{i}.{k}"
        and r["hash"] == sha([V, build(p), PRICE])
    )
    require(r["state"] in ("valid", "invalid"))
    return parse_answer(p, r["decision"])["ideas"] if r["state"] == "valid" else []


def execute(book):
    status("waiting_for_key")
    key = hidden()
    start = balance(key)
    require(start[0] >= Decimal(".436"))
    rows = []
    bad = 0
    try:
        for i in range(16):
            ans = {}
            for k, p in zip(ARMS, job(i), strict=True):
                r = book.call(RUN, f"round{i}.{k}", p, lambda body: http(key, body))
                rows.append(r)
                ans[k] = verified(r, k, i, p)
                bad = 0 if ans[k] else bad + 1
                status("running", calls=len(rows), valid=sum(u["state"] == "valid" for u in rows))
                if bad >= 2:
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
    status("finished", calls=len(rows), tariff=estimate["tariff_cny"])


def audit():
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("pragma integrity_check").fetchone()[0] == "ok")
        rows = [parse(x[0]) for x in db.execute("select receipt from calls order by rowid")]
        require(len(rows) == len(set(r["request_id"] for r in rows)) == 48)
        for i in range(16):
            ans = {
                k: verified(r, k, i, p)
                for k, p, r in zip(ARMS, job(i), rows[i * 3 : i * 3 + 3], strict=True)
            }
            require(ans == parse((D / f"reply{i}.json").read_bytes()))
        f = fees(rows)
        require(Decimal(f["tariff_cny"]) <= Decimal(".44"))
        f.update(balance=[parse(x[0]) for x in db.execute("select data from debit")], cash_invoice=None)
        return f


def main():
    spec = parse((O / "design.json").read_bytes())
    tok, micro = reserve("replace")
    require(micro * 48 <= 440000)
    h = sha([spec, PRICE, V, job(0), build(job(0)[0])])
    if len(sys.argv) == 1:
        print(h)
        return
    require(sys.argv[1:] == ["--execute", h])
    with closing(Editor(DB, "deepseek", (48, tok * 48, micro * 48))) as book:
        book.db.execute("create table if not exists debit(data text)")
        require(book.db.execute("select count(*) from calls").fetchone()[0] == 0)
        print("5F / api.deepseek.com / 48 calls max / CNY 0.44")
        execute(book)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        status("stopped", reason=type(exc).__name__)
        sys.exit(1)
