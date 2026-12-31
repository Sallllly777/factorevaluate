"""Dedicated interactive 5C.2 client. No API secret in argv, DB, files or inherited environment."""

import argparse
import json
import sys
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from http.client import HTTPSConnection
from pathlib import Path

from deepseek_local import hidden
from ledger import now
from prompts52 import PROBE, TEMPLATE, StudyBook, build
from protocol import MODEL, PRICE, accrual, canonical, parse, require, reserve, sha

ROOT = Path(__file__).resolve().parents[2] / ".local/llm_v1/study52"
DB = ROOT / "deepseek.sqlite3"
STATUS = ROOT / "status.json"
TZ = timezone(timedelta(hours=8))
CAP = 450000
RUN = "hs300-52"


def progress(state, **fields):
    data = canonical(dict(state=state, at=now(), **fields))
    STATUS.write_text(data, encoding="utf8")
    print(state, fields, flush=True)


def http(key, body=None):
    conn = HTTPSConnection("api.deepseek.com", timeout=60)
    try:
        auth = {"Authorization": "Bearer " + key}
        if body is None:
            conn.request("GET", "/user/balance", headers=auth)
        else:
            conn.request(
                "POST",
                "/chat/completions",
                body=canonical(body).encode(),
                headers=auth | {"Content-Type": "application/json"},
            )
        resp = conn.getresponse()
        data = resp.read(65537)
        require(len(data) <= 65536 and key.encode() not in data)
        return resp.status, data
    finally:
        conn.close()


def balance(key):
    code, data = http(key)
    if code != 200:
        progress("balance_check_failed", http=code)
        raise ValueError("balance")
    obj = parse(data)
    if obj["is_available"] is not True:
        progress("account_unavailable")
        raise ValueError("inactive")
    if not any(x["currency"] == "CNY" for x in obj["balance_infos"]):
        progress("no_cny_account")
        raise ValueError("currency")
    (row,) = [v for v in obj["balance_infos"] if v["currency"] == "CNY"]
    amounts = tuple(Decimal(row[k]) for k in ("total_balance", "granted_balance", "topped_up_balance"))
    require(all(a.is_finite() and a >= 0 for a in amounts) and amounts[0] == amounts[1] + amounts[2])
    return amounts


def band(stamp):
    t = datetime.fromisoformat(stamp).astimezone(TZ)
    if t.weekday() < 5 and (9 <= t.hour < 12 or 14 <= t.hour < 18):
        return "peak"
    return "offpeak"


def fees(rows):
    grouped = {}
    for r in rows:
        key = r["task"].split(".")[-1]
        g = grouped.setdefault(
            key,
            dict(
                calls=0, valid=0, hit=0, miss=0, output=0, reasoning=0, tariff_cny=Decimal(0), pending=0
            ),
        )
        g["calls"] += 1
        g["valid"] += int(r["state"] == "valid")
        if r["usage"] is None or r["state"] not in ("valid", "invalid"):
            g["pending"] += 1
            continue
        u = r["usage"]
        for k in ("hit", "miss", "output", "reasoning"):
            g[k] += u[k]
        g["tariff_cny"] += accrual(u, band(r["started"]))
        if band(r["started"]) != band(r["ended"]):
            g["pending"] += 1
    total = sum(g["tariff_cny"] for g in grouped.values())
    for g in grouped.values():
        g["tariff_cny"] = str(g["tariff_cny"])
    return dict(
        by_arm=grouped, tariff_cny=str(total), pending=sum(g["pending"] for g in grouped.values())
    )


def measure(before, after, fee):
    diff = [x - y for x, y in zip(before, after, strict=True)]
    match = (
        not fee["pending"]
        and min(diff) >= 0
        and abs(diff[0] - Decimal(fee["tariff_cny"])) <= Decimal("0.0001")
    )
    return dict(
        debit_cny=str(diff[0]),
        credit_debit_cny=str(diff[1]),
        cash_debit_cny=str(diff[2]),
        matches_tariff=match,
        source="exclusive_account_balance_difference",
    )


def load_jobs():
    jobs = json.loads((ROOT / "jobs.json").read_bytes())
    require(0 < len(jobs) <= 48 and len(jobs) % 2 == 0)
    require(len(set(j["task"] for j in jobs)) == len(jobs))
    for j in jobs:
        require(j["task"].split(".")[-1] in ("L0", "L1"))
        build(j["packet"])
    return [dict(task="probe", packet=PROBE), *jobs]


def check_row(r, j):
    require(
        r["provider"] == "deepseek"
        and r["run"] == RUN
        and r["task"] == j["task"]
        and r["version"] == TEMPLATE
        and r["hash"] == sha([TEMPLATE, build(j["packet"]), PRICE])
    )
    require(r["state"] in ("valid", "invalid"))
    if r["state"] == "valid":
        from prompts52 import interpret

        interpret(j["packet"], r["decision"])
    if j["task"] == "probe":
        require(r["state"] == "valid")


def invoke(jobs, key, b):
    progress("checking_account")
    start = balance(key)
    tok, price = reserve("replace")
    prior = b.db.execute("SELECT count(*) FROM calls").fetchone()[0]
    require(prior <= len(jobs))
    if start[0] * 1000000 < (len(jobs) - prior) * price:
        progress("below_reservation")
        raise ValueError("insufficient")
    rows = []
    try:
        for i, j in enumerate(jobs):
            r = b.call(RUN, j["task"], j["packet"], lambda body: http(key, body))
            rows.append(r)
            progress(
                "response",
                index=i + 1,
                total=len(jobs),
                state_api=r["state"],
                http=r["http"],
                cached=r["cached"],
            )
            check_row(r, j)
            if i == 0 and not prior:
                time.sleep(2)
                first = balance(key)
                require(0 <= start[0] - first[0] <= Decimal(price) / 1000000 + Decimal("0.0001"))
            if len(rows) >= 4 and all(x["state"] != "valid" for x in rows[-3:]):
                raise ValueError("invalid sequence")
    finally:
        if len(rows) > prior:
            f = fees(rows[prior:])
            for delay in (2, 4, 8):
                time.sleep(delay)
                change = measure(start, balance(key), f)
                if change["matches_tariff"]:
                    break
            with b.db:
                b.db.execute(
                    "INSERT INTO batches VALUES(?,?,?,?)", (prior, len(rows), canonical(change), now())
                )
    progress("finished", calls=len(rows), estimated_from_usage_cny=fees(rows)["tariff_cny"])


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--execute", help="SHA256 of the approved anonymous jobs")
    parser.add_argument("--settle", type=Path)
    args = parser.parse_args()
    jobs = load_jobs()
    tok, cny = reserve("replace")
    require(len(jobs) * cny <= CAP and MODEL == "deepseek-flash")
    if args.settle:
        require(DB.is_file() and not args.execute)
        with closing(StudyBook(DB, "deepseek")) as b:
            print("Settled CNY", b.reconcile(parse(args.settle.read_bytes())))
        return
    if not args.execute:
        print(
            "Offline only. Calls including probe",
            len(jobs),
            "micro CNY reserved",
            len(jobs) * cny,
            "digest",
            sha(jobs[1:]),
        )
        return
    require(args.execute == sha(jobs[1:]))
    print("5C.2 | api.deepseek.com | maximum 49 completions, 0.45 CNY reservation")
    with closing(
        StudyBook(DB, "deepseek", (len(jobs), tok * len(jobs), min(CAP, cny * len(jobs))))
    ) as b:
        b.db.execute(
            "CREATE TABLE IF NOT EXISTS batches(first INTEGER PRIMARY KEY,last INTEGER,change TEXT,stamp TEXT)"
        )
        require(
            not b.db.execute("SELECT 1 FROM calls WHERE status NOT IN ('valid','invalid')").fetchone()
        )
        if b.db.execute("SELECT count(*) FROM calls").fetchone()[0] == len(jobs):
            return
        progress("waiting_for_local_input")
        key = hidden()
        try:
            invoke(jobs, key, b)
        finally:
            del key


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print("Stopped. No automatic retry. Check the local run status.", flush=True)
        if STATUS.exists():
            try:
                prev = parse(STATUS.read_bytes())
                progress(
                    "stopped",
                    stage=prev["state"],
                    http=prev.get("http"),
                    api=prev.get("state_api"),
                    error=type(exc).__name__,
                )
            except Exception:
                pass
        sys.exit(1)
