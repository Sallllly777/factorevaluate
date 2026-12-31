"""Interactive, single-run client. Reads numeric packets only. Secret stays in the terminal process."""

import argparse
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path("modules/llm_v1").resolve()))

from decimal import Decimal

from compact_d2 import CAP, DB, ROOT, RUN, VERSION, Editor, build, interpret
from ledger import now
from live52 import fees, hidden, http, measure
from live57 import balance
from live_d2 import STATUS as PRIOR_STATUS
from live_d2 import bill as first_bill
from protocol import PRICE, canonical, parse, require, reserve, sha

STATUS = ROOT / "status.json"


def progress(state, **details):
    line = canonical(dict(state=state, at=now(), **details))
    STATUS.write_text(line, encoding="utf8")
    print(line, flush=True)


def job(i):
    require(1 <= i <= CAP)
    return ROOT / "packets" / f"{i}.json"


def check_row(i, p, r):
    require(
        r["version"] == VERSION
        and r["provider"] == "deepseek"
        and r["run"] == RUN
        and r["task"] == f"route{i}.L"
    )
    require(r["hash"] == sha([VERSION, build(p), PRICE]) and r["state"] in ("valid", "invalid"))
    if r["state"] == "valid":
        interpret(p, r["decision"])
    return r


def receive(i, p):
    if not DB.exists():
        return None
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute(
            "SELECT receipt FROM calls WHERE task=?", (sha(["deepseek", RUN, f"route{i}.L"]),)
        ).fetchone()
        if row is None:
            return None
        r = parse(row[0])
        if r["state"] == "pending":
            return None
        return check_row(i, p, r)


def bill():
    rows = [receive(i, parse(job(i).read_bytes())) for i in range(1, CAP + 1)]
    require(len({r["request_id"] for r in rows}) == CAP)
    out = fees(rows)
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
        out["balances"] = [
            parse(row[0]) for row in db.execute("SELECT delta FROM debit ORDER BY prior")
        ]
        rec = db.execute("SELECT record FROM settlements WHERE run=?", (RUN,)).fetchone()
        out["cash_paid_cny"] = parse(rec[0])["cash"] if rec else None
    return out


def audited_http(key, body, i):
    code, raw = http(key, body)
    if code == 200:
        try:
            obj = parse(raw)
            choice = obj["choices"][0]
            msg = choice["message"]
            x = parse(msg["content"])
            shape = dict(
                stopped=choice.get("finish_reason") == "stop",
                tool=bool(msg.get("tool_calls") or msg.get("function_call")),
                object=type(x) is dict,
                fields=len(x) if type(x) is dict else 0,
                id_only=type(x) is dict and set(x) == {"id"},
                integer=type(x) is dict and type(x.get("id")) is int,
            )
        except Exception:
            shape = {"unparseable": True}
        (ROOT / f"shape_{i}.json").write_text(canonical(shape), encoding="utf8")
    return code, raw


def execute(book, prior, key):
    start = balance(key)
    require(start[0] * 1000000 >= (CAP - prior) * reserve("allocate")[1])
    rows = []
    try:
        for i in range(1, CAP + 1):
            until = time.monotonic() + 600
            while not job(i).exists():
                require(time.monotonic() < until)
                time.sleep(0.5)
            p = parse(job(i).read_bytes())
            r = book.call(RUN, f"route{i}.L", p, lambda body, index=i: audited_http(key, body, index))
            rows.append(r)
            check_row(i, p, r)
            progress("response", n=i, valid=r["state"] == "valid")
            require(r["state"] == "valid" or (i > 1 and rows[-2]["state"] == "valid"))
    finally:
        if len(rows) > prior:
            progress("checking_debit", calls=len(rows))
            f = fees(rows[prior:])
            for wait in (3, 7, 15, 25):
                time.sleep(wait)
                delta = measure(start, balance(key), f)
                if delta["matches_tariff"]:
                    break
            with book.db:
                book.db.execute("INSERT INTO debit VALUES(?,?)", (prior, canonical(delta)))
    progress("finished", calls=len(rows), accrued=fees(rows)["tariff_cny"])


def main():
    a = argparse.ArgumentParser(allow_abbrev=False)
    group = a.add_mutually_exclusive_group()
    group.add_argument("--execute")
    group.add_argument("--settle")
    args = a.parse_args()
    tok, cost = reserve("allocate")
    prior_run = first_bill()
    require(parse(PRIOR_STATUS.read_bytes())["state"] == "finished" and prior_run["pending"] == 0)
    require(Decimal(prior_run["tariff_cny"]) * 1000000 + CAP * cost <= 330000)
    first = parse(job(1).read_bytes())
    identity = sha([VERSION, RUN, build(first), PRICE, CAP, parse((ROOT / "design.json").read_bytes())])
    if args.settle:
        require(DB.is_file())
        with closing(Editor(DB, "deepseek")) as book:
            book.reconcile(parse(Path(args.settle).read_bytes()))
        return
    if not args.execute:
        print("Offline preview", identity, CAP * cost)
        return
    require(args.execute == identity)
    with closing(Editor(DB, "deepseek", (CAP, CAP * tok, CAP * cost))) as book:
        book.db.execute("CREATE TABLE IF NOT EXISTS debit(prior INTEGER PRIMARY KEY,delta TEXT)")
        require(
            not book.db.execute(
                "SELECT 1 FROM calls WHERE status NOT IN ('valid','invalid')"
            ).fetchone()
        )
        prior = book.db.execute("SELECT count(*) FROM calls").fetchone()[0]
        if prior == CAP:
            return
        print("5D.2B | api.deepseek.com | 36 compact paths | total CNY 0.33", flush=True)
        progress("waiting_for_local_input")
        key = hidden()
        try:
            execute(book, prior, key)
        finally:
            del key


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        if STATUS.exists():
            progress("stopped", error=type(exc).__name__)
        sys.exit("Stopped without retry")
