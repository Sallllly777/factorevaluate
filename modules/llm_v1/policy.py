"""Pure, training-only replacement policies."""

from math import isfinite
from statistics import median


def conflict_veto(signs):
    if any(type(x) is not int or x not in (-1, 0, 1) for x in signs):
        raise ValueError("Invalid direction")
    return 1 in signs and -1 in signs


def stability(blocks, risk):
    if len(blocks) < 3:
        return dict(pass_gate=False, reasons=["insufficient"], median=None, loo=[], wins=0)
    for i, b in enumerate(blocks):
        if not (
            b["start"] < b["end"]
            and b["days"] > 0
            and isfinite(b["net"])
            and (i == 0 or blocks[i - 1]["end"] < b["start"])
        ):
            raise ValueError("Unsettled, overlapping or invalid block")
    n = sum(b["days"] for b in blocks)
    total = sum(b["net"] * b["days"] for b in blocks)
    loo = [(total - b["net"] * b["days"]) / (n - b["days"]) for b in blocks]
    wins = sum(b["net"] > 0 for b in blocks)
    reasons = list(risk)
    if wins * 2 <= len(blocks):
        reasons.append("no_majority")
    if min(loo) <= 0:
        reasons.append("leave_one_out")
    return dict(
        pass_gate=not reasons,
        reasons=reasons,
        median=median(b["net"] for b in blocks),
        loo=loo,
        wins=wins,
    )


def select(pool, policy):
    if policy not in ("B0", "R1", "R2a", "R2b"):
        raise ValueError(policy)
    if policy == "B0":
        return None
    rows = [r for r in pool if r["accepted"]]
    if policy == "R2a":
        rows = [r for r in rows if not conflict_veto(r["signs"])]
    if policy == "R2b":
        rows = [r for r in rows if r["stable"]["pass_gate"]]
        rows.sort(key=lambda r: (-r["stable"]["median"], r["traded"], r["id"]))
    else:
        rows.sort(key=lambda r: (-r["anchor_gain"], r["g"], r["id"]))
    return rows[0]["id"] if rows else None
