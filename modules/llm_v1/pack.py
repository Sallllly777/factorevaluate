"""Offline, anonymous fixtures. No dates, instruments, formulas or evaluation returns."""

import csv
from pathlib import Path

from fe_memory.base import check, file_hash, read, seal
from protocol import request
from reviews import baseline, eligible

DEST = Path(".local/llm_v1/packets.json")


def packet(role, rows):
    opts = []
    for i, r in enumerate(rows, 1):
        replace = role == "replace"
        if replace:
            check(r["accepted"])
        opts.append(
            dict(
                id=f"C{i}",
                net=round(r["anchor_gain"], 10) if replace else None,
                parent=round(r["parent_gain"], 10) if replace else None,
                votes=r["signs"],
            )
        )
    obj = dict(role=role, options=opts)
    request(obj)
    return obj


def packets():
    frozen, _ = baseline()
    out = []
    base = Path("reports/memory_v1")
    checks = read(base / read(base / "verification.json")["run"])["files"]
    check(file_hash(base / "pool.csv") == checks["pool.csv"])
    with (base / "pool.csv").open(encoding="utf-8-sig", newline="") as f:
        pool = {r["plan"]: r for r in csv.DictReader(f) if r["accepted"] == "True"}
    check(len(pool) == 4)
    for fold in frozen["folds"].values():
        for trial in fold["plans"]["pool"]["R1"]["rounds"]:
            for r in trial["rows"]:
                item = pool.pop(r["child"]["plan_id"], None)
                if item:
                    out.append(
                        packet(
                            "replace",
                            [
                                dict(
                                    accepted=True,
                                    anchor_gain=float(item["anchor_gain"]),
                                    parent_gain=float(item["parent_gain"]),
                                    signs=r["receipt"]["signs"],
                                )
                            ],
                        )
                    )
    check(not pool)
    for fold in frozen["folds"].values():
        plan = fold["plans"]["loop"]["R1"]
        for trial in plan["rounds"]:
            out.append(packet("allocate", [r["receipt"] for r in trial["rows"]]))
        out.append(packet("edit", [plan["rounds"][0]["rows"][0]["receipt"]]))
        rows = eligible(plan)
        if rows:
            out.append(packet("replace", rows))
    return out


def main(verify=False):
    if verify:
        check(DEST.is_file())
    obj = packets()
    seal(DEST, obj)
    print(len(obj), "offline fixtures, first four are 5B audit-only candidates")
