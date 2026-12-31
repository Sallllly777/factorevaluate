"""Freeze the same blind three-candidate decision for all six policies."""

import pandas as pd
from expand52 import OUT, ROOT, compare, periods, simulate
from fe_memory.base import FOUR, check, digest, inputs, read, seal
from fe_memory.history import blocks
from fe_memory.retrieve import vote
from fourth.portfolio import Panel
from policy import select, stability
from prompts52 import packets

from factor_evolution.search.generations.engine import gates
from factor_evolution.search.report import metrics


def shortlist(rows):
    chosen = []
    for r in sorted(rows, key=lambda r: (-r["anchor_gain"], r["id"])):
        if not any(x["seat"] == r["seat"] or x["id"] == r["id"] for x in chosen):
            chosen.append(dict(r))
        if len(chosen) == 3:
            break
    return sorted(chosen, key=lambda x: digest([x["t"], x["id"], 52]))


def lock(sample=None):
    data, src, cal = sample or inputs()
    design = read(ROOT / "design.json")
    check(design["snapshot"] == src["snapshot"] and digest(design["periods"]) == digest(periods(cal)))
    qualified = read(ROOT / "qualified.json")
    idx = data["mask"].index
    p = Panel(data, max(f["cut"] for f in design["periods"].values()))
    cache = {}

    def sim(node, a, b):
        key = (node["plan_id"] if node else "prior", a, b)
        if key not in cache:
            d = simulate(data, p, p.target(node), a, b)
            check(d.valuation.iloc[-1] == idx[b + 1])
            cache[key] = d
        return cache[key]

    record = {}
    audits = []
    jobs = []
    for t, v in design["periods"].items():
        rows = shortlist(qualified[t])
        check(v["cut"] + 1 < v["first"])
        for r in rows:
            signs = []
            for a, b in blocks(v["search"]):
                check(b <= v["search"])
                rec = compare(sim(None, a, b), sim(r["parent"], a, b), sim(r["node"], a, b))
                signs.append(vote(rec))
            items = []
            curves = []
            prior = []
            last = v["search"] + 1
            for a, b in v["review"]:
                check(last < a and b <= v["cut"])
                x, y = sim(None, a, b), sim(r["node"], a, b)
                last = b + 1
                prior.append(x)
                curves.append(y)
                items.append(
                    dict(
                        start=str(idx[a].date()),
                        end=str(idx[last].date()),
                        days=b - a,
                        net=float((y.net_bp - x.net_bp).mean()),
                    )
                )
            merged = pd.concat(curves)
            limits = gates(
                dict(net=r["parent_gain"]),
                dict(
                    net=r["anchor_gain"], control=metrics(pd.concat(prior)), treatment=metrics(merged)
                ),
                FOUR["gate"],
            )
            risk = [x for x in limits if x not in ("negative_net", "no_parent_gain", "below_anchor")]
            r.update(
                signs=signs,
                blocks=items,
                stable=stability(items, risk),
                train_traded=r["traded"],
                traded=float(merged.traded.mean()),
            )
            audits.append(
                dict(
                    period=t,
                    seat=r["seat"],
                    plan=r["id"],
                    votes=signs,
                    nets=[b["net"] for b in items],
                    reasons=r["stable"]["reasons"],
                )
            )
        rules = {k: select(rows, k) for k in ("B0", "R1", "R2a", "R2b")}
        record[t] = dict(**v, rows=rows, rules=rules)
        if rows:
            for arm, obj in packets(rows, t):
                jobs.append(dict(task=t + "." + arm, packet=obj))
        print(t, len(qualified[t]), len(rows), flush=True)
    check(0 < len(jobs) <= 48)
    seal(
        ROOT / "locked.json",
        dict(design=digest(design), qualified=digest(qualified), jobs=digest(jobs), record=record),
    )
    seal(ROOT / "jobs.json", jobs)
    pd.DataFrame(audits).to_csv(OUT / "audit.csv", index=False)
    print("jobs", len(jobs), digest(jobs), "locked", digest(record))
