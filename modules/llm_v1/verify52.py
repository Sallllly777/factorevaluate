"""Independent read-only accounting and display checks. No client import."""

import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from dashboard52 import BASE, records


def check(x):
    if not x:
        raise ValueError("5C.2 independent verification failed")


def main():
    s = json.loads((BASE / "score.json").read_bytes())
    d = records(BASE / "score_daily.csv")
    cases = records(BASE / "cases.csv")
    picks = records(BASE / "score_picks.csv")
    check(len(d) == 6 * 479 and len(picks) == 144)
    check(len({(r["t"], r["plan"]) for r in cases}) == len(cases))
    check(len({(r["arm"], r["period"]) for r in picks}) == len(picks))
    check(len({(r["arm"], r["signal"]) for r in d}) == len(d))
    short = {(r["t"], r["plan"]): r for r in cases if r["shortlist"] == "True"}
    check(set(Counter(x[0] for x in short).values()) == {3})
    for r in picks:
        if r["pick"]:
            x = short[r["period"], r["pick"]]
            check(abs(float(r["net_delta_fresh"]) - float(x["delta"])) < 1e-9)
    for arm, entry in s["arms"].items():
        daily = [r for r in d if r["arm"] == arm]
        total = sum(float(r["gross_bp"]) - 5 * (float(r["buy"]) + float(r["sell"])) for r in daily)
        check(math.isclose(total, entry["metrics"]["cumulative_bp"], abs_tol=1e-7))
        if arm in ("B0", "R1", "R2a", "R2b"):
            ref = [r for r in records(BASE / "cases_daily.csv") if r["arm"] == arm]
            check(ref == daily)
    db = Path(".local/llm_v1/study52/deepseek.sqlite3").resolve()
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
        check(con.execute("pragma integrity_check").fetchone() == ("ok",))
        receipts = [json.loads(r[0]) for r in con.execute("select receipt from calls")]
    check(len(receipts) == 49 and len({r["request_id"] for r in receipts}) == 49)
    for r in receipts:
        check(r["state"] == "valid" and r["http"] == 200 and r["reported"] == "deepseek-flash")
        check(r["started"][:13] == r["ended"][:13] == "2026-12-29T05")
    fee = (
        sum(
            Decimal("0.02") * u["hit"] + u["miss"] + 4 * u["output"]
            for u in (r["usage"] for r in receipts)
        )
        / 1000000
    )
    check(fee == Decimal(s["fees"]["tariff_cny"]))
    print(
        "Verified",
        len(cases),
        "cases,",
        len(picks),
        "choices,",
        len(d),
        "daily P&Ls,",
        len(receipts),
        "calls, CNY",
        fee,
    )


if __name__ == "__main__":
    main()
