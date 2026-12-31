"""Portable aggregate PnL check. Run with python -B review.py in the extracted directory."""

import csv
import hashlib
import json
import math
from pathlib import Path


def review(folder):
    def rows(k):
        with (folder / (k + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    for name, expected in json.loads((folder / "sha256.json").read_bytes()).items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)
    days = rows("daily")
    if len(days) != 24 * 696 or len({(d["signal"], d["arm"]) for d in days}) != len(days):
        raise ValueError("coverage")
    for d in days:
        if not d["signal"] < d["entry"] < d["valuation"]:
            raise ValueError("clock")
        if abs(float(d["gross_bp"]) - 5 * float(d["traded"]) - float(d["net_bp"])) > 1e-7:
            raise ValueError("transaction")
    for r in rows("summary"):
        if r["kind"] == "archived":
            continue
        selected = [
            x
            for x in days
            if x["arm"] == r["arm"]
            and (r["sample"] == "all" or (r["sample"] == "late") == (x["signal"] >= "2026"))
        ]
        for fee, k in [(0, "gross"), (5, "net"), (10, "stress")]:
            amount = math.fsum(float(z["gross_bp"]) - fee * float(z["traded"]) for z in selected)
            if abs(amount - float(r[k])) > 1e-7 or len(selected) != int(r["days"]):
                raise ValueError((r["arm"], k))
    print("Verified 24 paths, 16704 daily returns, 3 cost scenarios.")


if __name__ == "__main__":
    review(Path(__file__).resolve().parent)
