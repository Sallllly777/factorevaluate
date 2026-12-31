"""Deterministic evidence selection, conservative block votes and independent controls."""

from .base import CFG, digest


def vote(x):
    if x["accepted"] and min(x["parent_gain"], x["anchor_gain"]) > 0:
        return 1
    if max(x["parent_gain"], x["anchor_gain"]) < 0:
        return -1
    return 0


def clusters(records):
    groups = []
    for r in sorted(records, key=lambda x: (x["start"], x["end"], x["id"])):
        if not groups or r["start"] > groups[-1][0]:
            groups.append([r["end"], [r]])
        else:
            groups[-1][0] = max(groups[-1][0], r["end"])
            groups[-1][1].append(r)
    return [g for _, g in groups]


def retrieve(cases, row, strict=False):
    screen = row["screen"]

    def order(x):
        return (
            x["parent"] != row["parent"],
            x["parameter"] != row["parameter"],
            x["risky"] != screen["risky"],
            abs(x["turn"] - screen["turn"]),
            -int(x["end"].replace("-", "")),
            x["id"],
        )

    near = sorted(
        (x for x in cases if x["family"] == row["family"] and x["action"] == row["action"]), key=order
    )
    exact = [x for x in near if x["parent"] == row["parent"] and x["parameter"] == row["parameter"]]
    shared = [x for x in exact if x["task"] == "grid"]
    # Expanding whole-fold replays are dependent on every grid block they contain.
    # When a dedicated disjoint grid exists, keep expanding windows as diagnostics only.
    blocks = clusters(shared or exact)
    signs = []
    pos, neg = [], []
    for group in blocks:
        s = {vote(x) for x in group}
        signs.append(next(iter(s)) if len(s) == 1 else 0)
        for out, sign in [(pos, 1), (neg, -1)]:
            hits = [x for x in group if vote(x) == sign]
            if hits:
                out.append(min(hits, key=order))
    conflict = bool(pos and neg)
    directional = [s for s in signs if s]
    eligible = (
        len(directional) >= CFG["minimum"] and not conflict and (not strict or len(set(signs)) == 1)
    )
    level = directional[0] if eligible else 0
    state = (
        "cold_start"
        if not near
        else "diagnostic_only"
        if not exact
        else "conflict"
        if conflict
        else "local_support"
        if level
        else "insufficient"
    )

    def ids(rows, n):
        return [x["id"] for x in sorted(rows, key=order)[:n]]

    plus, minus = ids(pos, CFG["positive"]), ids(neg, CFG["negative"])
    other = [
        x for x in near if x["id"] not in plus + minus and (x not in (shared or exact) or not vote(x))
    ]
    return dict(
        state=state,
        level=level,
        near=len(near),
        exact=len(exact),
        clusters=len(blocks),
        signs=signs,
        support=plus,
        counter=minus,
        diagnostic=ids(other, 5 - len(plus) - len(minus)),
        evidence_hash=digest(sorted(x["id"] for x in near)),
    )


def choose(rows, cases, arm):
    for r in rows:
        s = r["screen"]
        r["receipt"] = retrieve(
            cases if arm in ("cold", "R1", "unanimous") else [], r, arm == "unanimous"
        )
        r["rejections"] = sum(x["seat"] == r["seat"] and not x["accepted"] for x in cases)
        shift = -r["receipt"]["level"]
        if arm == "count" and r["action"] != "weight":
            shift = r["rejections"]
        r["base_priority"] = [int(s["risky"]), -s["delta_ic"], s["turn"], r["seat"]]
        r["priority"] = [r["base_priority"][0], shift, *r["base_priority"][1:]]
    ref = min(rows, key=lambda x: x["base_priority"])
    top = min(rows, key=lambda x: x["priority"])
    return ref, top
