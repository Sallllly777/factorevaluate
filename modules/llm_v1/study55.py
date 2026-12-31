"""5C.3 round 3. Closed, offline search -> review -> target replay."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
import numpy as np
from control55 import CONFIG, ROOT, diversify
from evolve53 import Prefix
from expand52 import compare, simulate
from fe_memory.base import FOUR, check, digest, inputs, read, seal
from fourth.portfolio import Panel
from lineage55 import build, collision, fingerprint
from parents54 import ROOT as PREV
from selection53 import review, source

from factor_evolution.library.population import rank_ic
from factor_evolution.search.contracts import START
from factor_evolution.search.report import metrics


def source55():
    exp = read(PREV / "parents.json")
    folds, _ = source()
    check(
        digest(exp) == "c7850808b8001f2bbb6f6e6fe35d8113825d2f6af92c8cdc2bdf2b9bc6a5b60f"
        and exp["folds"] == digest(folds)
    )
    prior = read(PREV / "selection.json")["log"]
    check(digest(prior) == "4509c7ec47c5e8b8ea2139cf8d8e0ceb1aa531ad404d8c956063673b3c06da17")
    return folds, exp, prior


def training(data, p, nodes, parents, folds, allocation, prior):
    accounts = {}
    ics = {}
    mask = p.mask.iloc[START:].to_numpy().sum(axis=1).cumsum()
    coverage = {}
    for k, node in {"B0": None, **nodes}.items():
        accounts[k] = simulate(data, p, p.target(node), START, p.stop)
        if node:
            ics[k] = rank_ic(p.score(node).iloc[START:], data["label"].iloc[START : p.stop])
            coverage[k] = (
                p.scores[node["id"]].iloc[START:].notna().to_numpy().sum(axis=1).cumsum() / mask
            )
    print("Research paths calculated", flush=True)
    review_cache = {}
    log = {}
    for t, f in folds.items():
        n = f["search"]
        m = n - START
        train = {k: x.iloc[:m] for k, x in accounts.items()}
        b = train["B0"]
        check(b.valuation.iloc[-1] < p.mask.index[f["review"][0][0]] and f["cut"] + 1 < f["first"])
        base = metrics(b)
        records = {}
        index = {}
        collision(index, fingerprint(p.anchor, p.target(None), n), "B0")
        for k, node in nodes.items():
            x = train[k]
            parent = parents[k]
            cmp = compare(b, train[parent], x, base)
            marks = fingerprint(p.scores[node["id"]], p.target(node), n)
            repeat = collision(index, marks, k)
            ic = ics[k].iloc[:m]
            cover = float(coverage[k][m - 1])
            reasons = list(cmp["reasons"])
            if cover < FOUR["min_coverage"] or ic.count() < 0.8 * m or not np.isfinite(ic.mean()):
                reasons.append("support")
            if repeat is not None:
                reasons.append("duplicate")
            vs_seed = float((x.net_bp - train["G0"].net_bp).mean())
            if k.startswith(("G2", "G3")) and vs_seed <= 0:
                reasons.append("below_seed")
            risk = [
                v
                for v in reasons
                if v
                not in (
                    "negative_net",
                    "no_parent_gain",
                    "below_anchor",
                    "below_seed",
                    "support",
                    "duplicate",
                )
            ]
            r = dict(
                parent=parent,
                signal=marks[0],
                target=marks[1],
                duplicate=repeat,
                coverage=cover,
                vs_seed=vs_seed,
                anchor_gain=cmp["anchor_gain"],
                parent_gain=cmp["parent_gain"],
                traded=cmp["traded"],
                vol_delta=float((x.vol20_abs - b.vol20_abs).mean()),
                amount_delta=float((x.log_amount20_abs - b.log_amount20_abs).mean()),
                risk=risk,
                reasons=reasons,
                accepted=not reasons,
            )
            if k == "G1" and prior[t]["Fix"]["seat"] == "CN02":
                old = prior[t]["Fix"]
                check(old["reasons"] == reasons and abs(old["anchor_gain"] - r["anchor_gain"]) < 1e-9)
            records[k] = r
        # The two repair generations each receive one research slot. Never deploy on training data alone.
        choices = {}
        for gen in ("G2", "G3"):
            universe = [k for k in records if k.startswith(gen + "_")]

            def ranking(k, records=records):
                r = records[k]
                return (not r["accepted"], bool(r["risk"]), -r["anchor_gain"], r["traded"], k)

            winner = min(universe, key=ranking)
            choices[gen] = winner
            r = records[winner]
            if r["accepted"]:
                r["audit"] = review(data, p, nodes[winner], f, review_cache)
        valid = [
            k for k in choices.values() if "audit" in records[k] and not records[k]["audit"]["veto"]
        ]
        best = max(valid, key=lambda k, records=records: records[k]["audit"]["edge"], default=None)
        log[t] = dict(
            search=n,
            case=prior[t]["Fix"]["seat"] == "CN02",
            records=records,
            winners=choices,
            challenger=best,
            deployed=best if allocation[t]["selected"] == "CN02" else None,
        )
        print(t, choices, best, flush=True)
    return log, accounts


def run(sample, p, market):
    data, src, cal = sample
    folds, exp, prior = source55()
    allocation = diversify(exp)
    seal(
        ROOT / "design.json",
        dict(
            config=CONFIG,
            allocation=allocation,
            gate=FOUR["gate"],
            folds=digest(folds),
            expression="CN02",
            primary="G2_joint/G3_joint",
            base="Risk",
            official="DeployRisk",
        ),
    )
    print("Building trees", flush=True)
    nodes, parents, events = build(data, p, market, exp, folds, prior)
    seal(ROOT / "lineage.json", dict(nodes=nodes, parents=parents, events=events))
    print("Prefix checked", flush=True)
    log, accounts = training(data, p, nodes, parents, folds, allocation, prior)
    seal(ROOT / "selection.json", log)
    print("Selection closed", digest(log), flush=True)
    from report55 import report

    report(sample, p, folds, exp, nodes, allocation, log, accounts)


if __name__ == "__main__":
    sample = inputs()
    stop = max(v[-1] for v in sample[2].values())
    run(sample, Panel(sample[0], stop), Prefix(sample[0], stop))
    check(not guard)
