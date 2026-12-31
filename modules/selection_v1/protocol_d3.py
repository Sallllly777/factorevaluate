"""No exemplar, exact anonymized projection, independent permutation of three choices."""

import random
from pathlib import Path

from ledger import Book
from protocol import MODEL, canonical, require

ROOT = Path(".local/selection_v1")
DB = ROOT / "calls.sqlite3"
RUN = "selection-d3"
VERSION = "5D.3.1"
CAP = 78
SYSTEM = """Pick the strongest candidate for a small simulated trial. Return only a JSON object with exactly one field named id whose value is the chosen integer ID from the rows. Ranking must follow evidence, not ID or presentation order. Each row is [ID, edit type, review net edge per day, latest edge, gain over direct parent, extra turnover percent, style risk added, predicted win probability percent, expected net bp, expected downside bp, hard veto flag]. Prefer positive reliable net benefit with low downside and modest trading costs. Avoid vetoed rows. If all are weak select the least harmful one. Edit types in order: neutralize, short smoothing, long smoothing, invert, partial neutralization, reversal blend, innovation, liquidity. No trade instructions."""


def build(p):
    require(type(p) is dict and set(p) == {"role", "rows"} and p["role"] == "allocate")
    require(type(p["rows"]) is list and len(p["rows"]) == 3)
    for row in p["rows"]:
        require(
            type(row) is list
            and len(row) == 11
            and all(type(x) in (float, int) and abs(x) < 10000 for x in row)
        )
        require(
            type(row[0]) is int
            and type(row[1]) is int
            and 1 <= row[1] <= 8
            and 0 <= row[7] <= 100
            and row[9] >= 0
            and row[10] in (0, 1)
        )
    require(sorted(r[0] for r in p["rows"]) == [1, 2, 3])
    body = dict(
        model=MODEL,
        temperature=0,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
        stream=False,
        max_tokens=256,
        messages=[
            dict(role="system", content=SYSTEM),
            dict(role="user", content=canonical(dict(options=p["rows"]))),
        ],
    )
    require(len(canonical(body).encode()) + 128 <= 2000)
    return body


def interpret(p, obj):
    require(
        type(obj) is dict and set(obj) == {"id"} and type(obj["id"]) is int and obj["id"] in (1, 2, 3)
    )
    return obj


class Editor(Book):
    template = VERSION
    build = staticmethod(build)
    interpret = staticmethod(interpret)

    def quota(self, role):
        require(role == "allocate")
        return CAP


def packet(values, perm):
    p = dict(role="allocate", rows=[[i + 1, *values[j]] for i, j in enumerate(perm)])
    build(p)
    return p


def permutations(i):
    a = [0, 1, 2]
    random.Random(53180 + i).shuffle(a)
    return [a, a[1:] + a[:1]]


def probes():
    out = []
    for champion in range(3):
        values = [
            [1, -3, -2, -2, 6, 0.4, 27, -15, 24, 0],
            [2, -4, -1, -3, 7, 0.4, 26, -11, 22, 0],
            [3, -2, -4, -2, 6, 0.4, 24, -10, 22, 0],
        ]
        values[champion] = [champion + 1, 5, 4, 3, 0, 0.01, 82, 20, 2, 0]
        for order in [[0, 1, 2], [1, 2, 0]]:
            out.append(packet(values, order))
    return out


def gate(ids):
    if len(ids) != 6:
        return False
    return ids == [1, 3, 2, 1, 3, 2]


def hard(z):
    return bool({"data", "dd", "duplicate"} & set(z["veto"].split("|")) or z["cap"] < 0.05)


def projection(z, v):
    a = [
        z["review"],
        z["recent"],
        z["direct"],
        100 * z["turn"],
        z["risk"],
        100 * v["prob"],
        v["expected"],
        v["loss"],
    ]
    return [z["op"], *[round(float(x), 3) for x in a], int(hard(z))]


def jobs():
    from fit_d3 import dataset
    from study_d3 import read

    data = dataset()
    fc = read(ROOT / "forecast.json")["pred"]
    idx = {(x["pool"], x["t"], x["slot"]): x for x in fc}
    results = probes()
    for r in data:
        if r["pool"] != "Conditional":
            continue
        values = [projection(z, idx[r["pool"], r["t"], z["slot"]]) for z in r["candidates"]]
        for order in permutations(r["i"]):
            results.append(packet(values, order))
    require(len(results) == CAP)
    return results


def prepare_jobs():
    from portfolio_d3 import design
    from study_d3 import seal

    seal(ROOT / "design.json", design())
    seal(ROOT / "jobs.json", jobs())
