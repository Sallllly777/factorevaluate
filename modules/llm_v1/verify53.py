"""Independent read-only verification on the 2026-12-29 snapshot, no paid calls."""

import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from dashboard53 import OUT, records


def check(ok):
    if not ok:
        raise ValueError("5C.3 mismatch")


def main():
    home = Path(".local/llm_v1/study53")
    r = json.loads((OUT / "report.json").read_bytes())
    a = records(OUT / "audit.csv")
    edits = records(OUT / "edits.csv")
    check(len(a) == 238 and len(edits) == len({(x["period"], x["arm"]) for x in edits}) == 96)
    for key in ("old", "new"):
        rows = [x for x in a if x[key] == "True"]
        check(len(rows) == len({(x["period"], x["seat"]) for x in rows}) == 72)
        k = "R1" if key == "old" else "PoolKeep"
        check(sum(float(x["gain"]) > 1e-10 for x in rows) == r["arms"][k]["positive"])
    for stage in ("report", "online"):
        rows = records(OUT / (stage + "_daily.csv"))
        data = json.loads((OUT / (stage + ".json")).read_bytes())
        for k, item in (data["arms"] if stage == "report" else data).items():
            daily = [x for x in rows if x["arm"] == k]
            check(len(set(x["signal"] for x in daily)) == len(daily) == 479)
            pnl = sum(float(x["gross_bp"]) - 5 * (float(x["sell"]) + float(x["buy"])) for x in daily)
            check(math.isclose(pnl, item["metrics"]["cumulative_bp"], abs_tol=1e-7))
    counts = Counter(x["arm"] for x in edits if x["used"] == "True")
    for k in ("G0", "G1", "L2", "L2M"):
        if not counts[k]:
            check(r["arms"][k]["vs"]["PoolKeep"]["different_days"] == 0)
    online = json.loads((home / "online-picks.json").read_bytes())
    check(all(not x["max_valuation"] or x["max_valuation"] < x["asof"] for x in online.values()))
    with closing(
        sqlite3.connect((home / "deepseek.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        calls = [json.loads(x[0]) for x in db.execute("SELECT receipt FROM calls")]
        check(db.execute("PRAGMA integrity_check").fetchone() == ("ok",))
    check(len(calls) == len({x["request_id"] for x in calls}) == 48)
    check(
        all(x["http"] == 200 and x["started"][:13] == x["ended"][:13] == "2026-12-29T09" for x in calls)
    )
    charge = (
        sum(
            Decimal(".04") * x["hit"] + 2 * x["miss"] + 8 * x["output"]
            for x in (c["usage"] for c in calls)
        )
        / 1000000
    )
    check(charge == Decimal(r["fees"]["tariff_cny"]))
    print(
        "Verified 238 opportunities, 96 proposals, all arm P&Ls and 48 distinct API calls. CNY", charge
    )


if __name__ == "__main__":
    main()
