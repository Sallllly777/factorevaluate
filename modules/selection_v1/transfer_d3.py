"""Post hoc transfer checks. Same budgets, all learners on original WideE candidates.
One additional controlled diagnostic asks if the anonymized pair picks a good pilot."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("tools").resolve()))
from offline_guard import install

if __name__ == "__main__":
    guard = install()
import study_d3 as d
from portfolio_d3 import allocate, decoded, design, execute, merit, pred, results
from protocol_d3 import hard
from run5d import save_daily

PLANS = {
    **{"Wide_" + m: ("Wide", m) for m in ("trial", "ridge", "logit", "tree", "knn", "scale")},
    "PairOnly": ("Conditional", "pair"),
    "LocalOnly": ("Conditional", "local"),
    "Stage": ("Wide", "stage"),
}


def staged(r, fc, hist):
    # Independent diagnostic: existing core weight is the ceiling. Start smaller on
    # first use. Restore on positive settled trial or a profitable earlier deployment.
    base = dict(r["base"])
    changes = 0
    for key, w in list(base.items()):
        old = [x for x in hist if x["key"] == key]
        funded = [x for x in old if x["held"]]
        good = bool(old and old[-1]["y"] > 0) or bool(funded and funded[-1]["pilot_live"] > 0)
        if not good and w > 0.10:
            base[key] = 0.10
            changes += 1
    positions, trace = allocate(dict(r, base=list(base.items())), "tree", fc, hist)
    trace.update(scaled=changes)
    return positions, trace


def pilot(r, fc, vote):
    z = [x for x in r["candidates"] if not hard(x)]
    if not z:
        return {}, dict(reason="blocked")
    k = max(z, key=lambda x: (x["slot"] == vote, merit("mix", x, fc[r["pool"], r["t"], x["key"]])))
    return {k["key"]: min(k["cap"], 0.075)}, dict(
        reason="pair" if k["slot"] == vote else "local", selected=k["key"]
    )


def run():
    d.check(design() == d.read(d.ROOT / "design.json"))
    fc = pred()
    data = {(r["t"], r["pool"]): r for r in d.read(d.ROOT / "pools.json")["rows"]}
    ids, _ = results()
    daily = []
    decisions = []
    funding = []
    states = {n: {} for n in PLANS}
    labels = {n: [] for n in PLANS}
    for sample in ("dev", "test"):
        eng = d.Engine(sample)
        for t in eng.folds:
            for n, (pool, m) in PLANS.items():
                r = data[t, pool]
                i = r["i"]
                hist = [v for v in labels[n] if v["maturity"] < r["first"]]
                if m in ("pair", "local"):
                    a, trace = pilot(r, fc, decoded(ids, i) if m == "pair" else None)
                elif m == "stage":
                    a, trace = staged(r, fc, hist)
                else:
                    a, trace = allocate(r, m, fc, hist)
                d.check(len(a) <= 3 and sum(a.values()) <= 0.500001)
                row, details, y = execute(eng, r, a, states[n], "split")
                save_daily(daily, eng, t, n, y)
                meta = dict(arm=n, t=t, i=i, pool=pool)
                decisions.append(
                    dict(
                        **meta,
                        **trace,
                        **row,
                        speed="split",
                        first=r["first"],
                        latest=max((v["maturity"] for v in hist), default=-1),
                    )
                )
                labels[n].extend(details)
                funding.extend(dict(**meta, **v) for v in details)
        del eng
    d.seal(
        d.ROOT / "transfer.json",
        dict(daily=daily, decisions=decisions, funding=funding, code=d.file_hash(Path(__file__))),
    )
    print("Matched diagnostics", len(daily))


if __name__ == "__main__":
    run()
    d.check(not guard)
