"""Predefined 35 non-anchor seeds x six edits, 24 chronological periods.
Only causal daily series are shared. No cross-time scores or full-sample thresholds.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from fe_memory.base import FOUR, check, file_hash, inputs, read, seal
from fourth.evolve import modify, seed_node
from fourth.portfolio import Panel, risk_stats
from prefix import schedule

from factor_evolution.evaluation.replay import replay
from factor_evolution.library.population import rank_ic
from factor_evolution.library.registry import Library
from factor_evolution.search.contracts import START
from factor_evolution.search.generations.engine import gates
from factor_evolution.search.report import metrics

ROOT = Path(".local/llm_v1/study52")
OUT = Path("reports/llm_v1/study52")
MENU = [(k, x) for k, v in FOUR["actions"].items() for x in v]


def periods(cal):
    res = {}
    for fold, (_, a, b) in cal.items():
        edges = np.linspace(a, b, 13 if fold == "25" else 7, dtype=int)
        for i, (start, end) in enumerate(zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True)):
            cut = start - 2
            search, review = schedule(cut)
            res[fold + "-" + str(i + 1).zfill(2)] = dict(
                fold=fold, search=search, review=review, cut=cut, first=start, stop=end
            )
    check(len(res) == 24 and sum(x["stop"] - x["first"] for x in res.values()) == 479)
    return res


def simulate(data, p, target, a, b, price=False):
    held = []
    d, *_ = replay(
        target.reindex(data["mask"].index, fill_value=0.0),
        data["size"],
        data["market"],
        data["permits"],
        a,
        stop=b,
        cost_bp=5,
        positions=held,
    )
    pos = np.array(held)
    d = d.join(risk_stats(pos, d.index, p.z, p.risk))
    if price:
        from fe_memory.costs import reprice

        d = reprice(pd.DataFrame(pos, index=d.index, columns=target.columns), d, data["market"])
    return d


def gain(a, b):
    check(a.index.equals(b.index))
    return float((b.net_bp - a.net_bp).mean())


def compare(base, parent, child, mb=None):
    left = gain(parent, child)
    right = gain(base, child)
    m = metrics(child)
    reasons = gates(
        dict(net=left), dict(net=right, control=mb or metrics(base), treatment=m), FOUR["gate"]
    )
    return dict(
        parent_gain=left,
        anchor_gain=right,
        accepted=not reasons,
        reasons=list(reasons),
        gross=float((child.gross_bp - base.gross_bp).mean()),
        traded=m["traded"],
    )


def search():
    data, src, cal = inputs()
    periods_by_id = periods(cal)
    seeds = {k: family for family, keys in src["lanes"].items() for k in keys}
    check(len(seeds) == 35 and len(MENU) == 6)
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(
        ROOT / "design.json",
        dict(
            snapshot=src["snapshot"],
            code=file_hash(Path(__file__)),
            periods=periods_by_id,
            menu=MENU,
            seeds=seeds,
            limit=3,
            order="best vs anchor per distinct parent, then plan ID",
        ),
    )
    end = max(v["search"] for v in periods_by_id.values())
    panel = Panel(data, end)
    base = simulate(data, panel, panel.target(None), START, end)
    base_metrics = {t: metrics(base.iloc[: v["search"] - START]) for t, v in periods_by_id.items()}
    allrows = []
    with Library(ROOT / "registry.sqlite3", data["task"]) as lib:
        for i, (alias, family) in enumerate(seeds.items(), 1):
            path = ROOT / (alias + ".json")
            if path.exists():
                allrows.extend(read(path))
                continue
            rows = []
            p = seed_node(lib, dict(src["meta"][alias], alias=alias, family=family), panel)
            parent = simulate(data, panel, panel.target(p), START, end)
            for j, (op, value) in enumerate(MENU):
                if op == "structure" and (
                    src["meta"][alias]["stateful"] or src["meta"][alias]["history"] > 80
                ):
                    continue
                node = modify(
                    lib,
                    p,
                    dict(action=op, parameter=value, hypothesis="5C2 fixed menu"),
                    "5c2/" + alias,
                )
                target = panel.target(node)
                daily = simulate(data, panel, target, START, end)
                ic = rank_ic(panel.score(node).iloc[START:], panel.labels)
                component = panel.scores[node["id"]].iloc[START:]
                unique = component.nunique(axis=1).gt(1)
                counts = component.notna().sum(axis=1)
                avail = panel.mask.iloc[START:].sum(axis=1)
                for t, v in periods_by_id.items():
                    n = v["search"] - START
                    check(daily.valuation.iloc[n - 1] < data["mask"].index[v["review"][0][0]])
                    if (
                        counts.iloc[:n].sum() < FOUR["min_coverage"] * avail.iloc[:n].sum()
                        or unique.iloc[:n].mean() < 0.8
                        or ic.iloc[:n].count() < 0.8 * n
                        or not np.isfinite(ic.iloc[:n].mean())
                    ):
                        continue
                    r = compare(base.iloc[:n], parent.iloc[:n], daily.iloc[:n], base_metrics[t])
                    rows.append(
                        dict(
                            t=t,
                            id=node["plan_id"],
                            seat=alias,
                            action=op,
                            parameter=value,
                            g=j + 1,
                            **r,
                            **(dict(node=node, parent=p) if r["accepted"] else {}),
                        )
                    )
                panel.targets.pop(node["plan_id"], None)
            panel.targets.pop(p["plan_id"], None)
            seal(path, rows)
            allrows.extend(rows)
            print(i, alias, len(rows), sum(r["accepted"] for r in rows), flush=True)
        lib.audit()
    winners = {t: [] for t in periods_by_id}
    for r in allrows:
        if r["accepted"]:
            winners[r["t"]].append(r)
    seal(ROOT / "qualified.json", winners)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("node", "parent")} for r in allrows]).to_csv(
        OUT / "screen.csv", index=False
    )
    print(
        "screened",
        len(allrows),
        "qualified",
        sum(map(len, winners.values())),
        list(map(len, winners.values())),
    )
