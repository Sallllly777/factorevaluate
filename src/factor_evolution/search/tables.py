"""Freeze shared proxy data before allocating any expensive simulations."""

from pathlib import Path
from time import perf_counter

from ..expression.contracts import digest
from ..expression.research import file_hash
from ..library.budget import Budget
from ..library.hs300 import read, write
from .contracts import HOME, LIMITS, WINDOWS, training_view
from .diagnostics import diagnose, freeze
from .seeds import load_seeds


def table_key(source, v, seeds):
    root = Path(__file__).parent
    return digest(
        [
            v.context,
            source["screen_key"],
            seeds,
            [file_hash(root / n) for n in ("contracts.py", "seeds.py", "diagnostics.py", "tables.py")],
        ]
    )


def make_table(source, view, seeds, meter):
    key = table_key(source, view, seeds)
    folder = HOME / "tables" / key[:24]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "table.json"
    meter.recover()
    if path.exists():
        doc = read(path)
        body = doc["table"]
        if (
            key != doc["key"]
            or digest({k: v for k, v in body.items() if k != "identity"}) != body["identity"]
            or body["context"] != view.context
        ):
            raise ValueError("Table cache drift")
        cached = {r["key"]: r for r in body["rows"]}
    else:
        cached = {}
    rows = []
    started = perf_counter()
    for s in seeds:
        for n in WINDOWS:
            name = f"{s['alias']}/{n}"

            def evaluate(s=s, n=n, name=name):
                return cached[name] if cached else diagnose(s, view, n)

            identity = {"table": key, "formula": s["id"], "window": n}
            if n == 1:
                meter.run("seed/" + name, identity, {"expressions": 1}, evaluate)
            item = meter.run("window/" + name, identity, {"expressions": 1}, evaluate)
            rows.append(item)
    if not cached:
        body = freeze(seeds, rows, view)
        doc = {"key": key, "table": body, "seconds": perf_counter() - started}
        write(path, doc)
    if rows != body["rows"] or len(rows) != 18 or meter.status()["charged"]["expressions"] != 24:
        raise ValueError("Expression budget or journal mismatch")
    return body


def screen_arm(data, source, fold, cut, arm, meter):
    cutoff = source["choices"][fold]["valuation"]
    seeds = load_seeds(source, fold, cutoff, arm)
    view = training_view(data, cut, cutoff)
    return make_table(source, view, seeds, meter)


def next_table(data, source, cut, db, uid):
    meter = Budget(db, uid, "development", "next", {**LIMITS, "accounts": 0})
    table = screen_arm(data, source, "next", cut, "S3", meter)
    return {"table": table, "budget": meter.status(), "status": "unvalidated"}
