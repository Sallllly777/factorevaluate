"""Isolated, single-batch paid editor. No access to evaluation files."""

import argparse
import json
import sqlite3
import sys
import time
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from grammar53 import VERSION, Editor, build, interpret
from ledger import now
from live52 import fees, hidden, http, measure
from protocol import PRICE, canonical, parse, require, reserve, sha

ROOT = Path(__file__).resolve().parents[2] / ".local/llm_v1/study53"
DB = ROOT / "deepseek.sqlite3"
RUN = "hs300-53"
STATUS = ROOT / "status.json"


def progress(state, **kw):
    STATUS.write_text(canonical(dict(at=now(), state=state, **kw)), encoding="utf8")
    print(state, kw, flush=True)


def balance(key):
    code, data = http(key)
    if code != 200:
        progress("balance_unavailable", http=code)
        raise ValueError("account")
    info = parse(data)
    (b,) = [x for x in info["balance_infos"] if x["currency"] == "CNY"]
    amounts = tuple(Decimal(b[x]) for x in ("total_balance", "granted_balance", "topped_up_balance"))
    require(all(x.is_finite() and x >= 0 for x in amounts) and amounts[0] == amounts[1] + amounts[2])
    return amounts


def jobs():
    tasks = json.loads((ROOT / "jobs.json").read_bytes())
    require(len(tasks) == 48 and len({j["task"] for j in tasks}) == 48)
    for j in tasks:
        build(j["packet"])
    return tasks


def wire(j):
    if j["task"].split(".")[0] in ("24H1-01", "24H1-02"):
        return j["packet"]
    return dict(j["packet"], encoding="flat2")


def validate(j, r):
    require(
        r["run"] == RUN
        and r["provider"] == "deepseek"
        and r["version"] == VERSION
        and j["task"] == r["task"]
    )
    require(r["hash"] == sha([VERSION, build(wire(j)), PRICE]) and r["state"] in ("valid", "invalid"))
    if r["state"] == "valid":
        interpret(j["packet"], r["decision"])


def receipts():
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
        rows = [parse(r[0]) for r in db.execute("SELECT receipt FROM calls ORDER BY rowid")]
        charges = list(db.execute("SELECT first,last,change FROM batches ORDER BY first"))
        settled = db.execute("SELECT record FROM settlements WHERE run=?", (RUN,)).fetchone()
    for j, r in zip(jobs(), rows, strict=True):
        validate(j, r)
    require(len({r["request_id"] for r in rows}) == 48)
    f = fees(rows)
    f["cash_paid_cny"] = parse(settled[0])["cash"] if settled else None
    f["balances"] = [dict(first=a, last=b, **parse(change)) for a, b, change in charges]
    return {r["task"]: r for r in rows}, f


def execute(b, tasks, key, prior):
    progress("checking_account")
    start = balance(key)
    require(start[0] * 1000000 >= (48 - prior) * reserve("edit")[1])
    rows = []
    try:
        for i, j in enumerate(tasks):
            r = b.call(RUN, j["task"], wire(j), lambda body: http(key, body))
            rows.append(r)
            progress("response", n=i + 1, api=r["state"], http=r["http"])
            validate(j, r)
            # The final 12 tasks form a fixed batch after the 36-call checkpoint.
            # Invalid structured replies still count and are never deployed or retried.
            if prior < 36 and i >= prior + 3 and all(x["state"] != "valid" for x in rows[-4:]):
                raise ValueError("too many invalid")
    finally:
        if len(rows) > prior:
            f = fees(rows[prior:])
            progress("checking_debit", calls=len(rows))
            for delay in (3, 7, 15, 25):
                time.sleep(delay)
                change = measure(start, balance(key), f)
                if change["matches_tariff"]:
                    break
            with b.db:
                b.db.execute("INSERT INTO batches VALUES(?,?,?)", (prior, len(rows), canonical(change)))
    progress("finished", calls=len(rows), tariff_cny=fees(rows)["tariff_cny"])


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--execute")
    g.add_argument("--settle", type=Path)
    args = parser.parse_args()
    tasks = jobs()
    tok, cny = reserve("edit")
    require(48 * cny <= 680000)
    if args.settle:
        require(DB.is_file())
        with closing(Editor(DB, "deepseek")) as b:
            print("CNY settled", b.reconcile(parse(args.settle.read_bytes())))
        return
    if not args.execute:
        print("Offline preview", sha(tasks), 48 * cny)
        return
    require(args.execute == sha(tasks))
    print("5C.3 | api.deepseek.com | 48 edits, CNY 0.68 reservation", flush=True)
    with closing(Editor(DB, "deepseek", (48, 48 * tok, 48 * cny))) as b:
        b.db.execute(
            "CREATE TABLE IF NOT EXISTS batches(first INTEGER PRIMARY KEY,last INTEGER,change TEXT)"
        )
        require(
            not b.db.execute("SELECT 1 FROM calls WHERE status NOT IN ('valid','invalid')").fetchone()
        )
        prior = b.db.execute("SELECT count(*) FROM calls").fetchone()[0]
        if prior == 48:
            return
        progress("waiting_for_local_input")
        key = hidden()
        try:
            execute(b, tasks, key, prior)
        finally:
            del key


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        if STATUS.exists():
            prev = parse(STATUS.read_bytes())
            progress("stopped", stage=prev["state"], http=prev.get("http"), error=type(exc).__name__)
        sys.exit("Stopped; no automatic retry.")
