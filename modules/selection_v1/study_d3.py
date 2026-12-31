"""Candidate pools, maturity clocks and an identically funded shadow label for every slot."""

import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(p).resolve())
    for p in (
        "tools",
        "src",
        "modules/outer_v1",
        "modules/paths_v1",
        "modules/llm_v1",
        "modules/memory_v1/src",
    )
]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from copy import deepcopy

import numpy as np
import pandas as pd
from audit5d import Lane, decision
from engine5d import Engine
from execution_d2 import smooth
from fe_memory.base import check, file_hash, read, seal
from menu56 import OPS
from policy5d import choose, visible
from route_d2 import posterior
from run5d import configure, finish
from study_d2 import OUT as PRIOR
from width5d import Policy, slate

ROOT = Path(".local/selection_v1")
OUT = Path("reports/selection_v1")
POOLS = ("Wide", "Conditional")


def files():
    m = read(PRIOR / "manifest.json")
    for f, h in m.items():
        check(file_hash(PRIOR / f) == h)
    return m


def parts(row):
    if not row["keys"]:
        return []
    return list(zip(row["keys"].split("|"), map(float, row["weights"].split("|")), strict=True))


def conditional(engine, t, lane, current):
    first = engine.folds[t]["first"]
    seen = {k for r in lane.queue[-3:] for k in r}
    past = visible(lane.evidence, first)
    state = int(engine.pack.state.iloc[first])
    child = current[-1]
    reason = "novel"
    # Keep the strongest lineage intact; only the third slot can be reassigned.
    if child in seen:
        old = [x for x in past if x["child"] == child]
        family = [x for x in past if x["parent"] == child]
        if not old:
            reason = "await_settlement"
        elif old[-1]["marginal"] > 0 or old[-1]["buffer_bp"] > 0:
            reason = "profitable"
        elif old[-1]["state"] != state:
            reason = "changed_state"
        elif any(x["marginal"] > 0 and x["parent_bp"] > 0 for x in family):
            reason = "has_good_child"
        else:
            parent = child.rsplit("/", 1)[0]
            used = parent.split("/")[1:] + [a for a in OPS if parent + "/" + a in seen.union(current)]
            alt = choose(engine.bank.info(parent, engine.folds[t]["search"]), used, [])
            reason = "no_alternative"
            if alt:
                current = current[:2] + [parent + "/" + alt]
                reason = "redirect"
    check(len(set(current)) == 3)
    return current, reason, max((x["maturity"] for x in past), default=-1)


def shadow(eng, t, current, book):
    f = eng.folds[t]
    mask = eng.pack.p.mask.iloc[f["first"] : f["stop"]].fillna(False).to_numpy(dtype=bool)
    old, tail = book.get(f["fold"], (eng.empty, None))
    base = eng.orders(t, [])

    def trial(z):
        w = smooth(z, z[0] if tail is None else tail, mask)
        return eng.play(t, w, old)

    keep = trial(base)
    book[f["fold"]] = (keep["end"], base[-1])
    results = []
    for k in current:
        y = trial(eng.orders(t, [(k, 0.25)]))
        edge = float((y["net"] - keep["net"]).sum())
        cost = float((y["traded"] - keep["traded"]).sum() * 5)
        results.append((edge, cost))
    return results


def features(engine, t, i, pi, history, k):
    f = engine.folds[t]
    x = engine.getscore(t, k)
    s = x["series"]
    stats = engine.bank.info(k, f["search"])
    root = k.split("/")[0]
    op = k.split("/")[-1]
    same = [r for r in history if r["child"] == k]
    opmem = posterior([r for r in history if r["child"].endswith("/" + op)], i, x["state"])
    rootmem = posterior([r for r in history if r["child"].split("/")[0] == root], i, x["state"])
    return dict(
        key=k,
        op=OPS.index(op) + 1,
        depth=k.count("/"),
        state=x["state"],
        train=float(x["train"]),
        review=float(x["review"]),
        direct=float(x["parent_review"]),
        blocks=x["parent_blocks"],
        recent=float(x["last_block"]),
        vol=float(np.std(s)),
        risk=float(x["risk"]),
        turn=float(x["turn"]),
        shift=float(x["shift"]),
        cap=float(x["cap"]),
        veto=x["veto"],
        family=x["family"],
        opmem=float(opmem),
        rootmem=float(rootmem),
        repeat=len(same),
        last=float(same[-1]["marginal"] if same else 0),
        robust=float(x["robust"]),
        quality=float(stats["objective"]),
        coverage=float(stats["coverage"]),
        decay=float(x["review"] - x["train"]),
        series=s.tolist(),
    )


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    m = files()
    old = pd.read_csv(PRIOR / "decisions.csv", keep_default_na=False)
    prior = {x["period"]: x for x in old[old.arm == "WideE"].to_dict("records")}
    stacks = {k: [Policy()] for k in POOLS}
    last = {k: [0, 0, 0, 0] for k in POOLS}
    books = {k: {} for k in POOLS}
    actors = {k: Lane() for k in POOLS}
    trials = {}
    periods = []
    events = []
    i = 0

    def settle(cut):
        for k, (probe, actor, event) in trials.items():
            if event["epoch"]:
                last[k] = finish(
                    "E",
                    event["epoch"],
                    stacks[k],
                    probe,
                    event,
                    actors[k].history[-4:],
                    actor.history[-4:],
                    cut,
                )
                events.append(event)

    for sample in ["dev", "test"]:
        eng = Engine(sample)
        for t, f in eng.folds.items():
            if i % 4 == 0:
                settle(f["first"])
                trials = {}
                for k in POOLS:
                    new, action, refs, _ = configure(
                        "E", i, f["first"], actors[k], stacks[k], last[k], False
                    )
                    trials[k] = (
                        new,
                        deepcopy(actors[k]),
                        dict(pool=k, epoch=i // 4, action=action, refs=refs),
                    )
            for k in POOLS:
                lane = actors[k]
                pi = stacks[k][-1]
                g = slate(eng, t, i, pi, lane)
                action = "baseline"
                initial = g[-1]
                hist = visible(lane.evidence, f["first"])
                latest = max((r["maturity"] for r in hist), default=-1)
                if k == "Conditional":
                    g, action, latest = conditional(eng, t, lane, g)
                check(latest < f["first"] and f["cut"] + 1 < f["first"])
                candidates = [features(eng, t, i, pi, hist, key) for key in g]
                row, _, _, traces = decision(eng, t, i, lane, k, pi, "Fixed", g)
                if k == "Wide":
                    saved = prior[t]
                    check(
                        row["generation"] == saved["generation"]
                        and row["keys"] == saved["keys"]
                        and abs(row["net"] - saved["net"]) < 1e-7
                    )
                new, actor, event = trials[k]
                decision(eng, t, i, actor, "trial", new, "Fixed", g)
                outcomes = shadow(eng, t, g, books[k])
                base = parts(row)
                extras = {key: features(eng, t, i, pi, hist, key) for key, _ in base if key not in g}
                for slot, (z, (edge, cost)) in enumerate(zip(candidates, outcomes, strict=True), 1):
                    audit = next(x for x in traces if x["key"] == z["key"])
                    z.update(
                        y=edge, cost=cost, slot=slot, legacy=audit["value"], admitted=audit["chosen"]
                    )
                periods.append(
                    dict(
                        i=i,
                        t=t,
                        pool=k,
                        fold=f["fold"],
                        first=f["first"],
                        maturity=f["stop"] + 1,
                        latest=latest,
                        action=action,
                        initial=initial,
                        base=[list(b) for b in base],
                        candidates=candidates,
                        extras=extras,
                    )
                )
            print(t, flush=True)
            i += 1
        del eng
    settle(f["stop"] + 1)
    check(i == 36 and len(events) == 16)
    seal(
        ROOT / "pools.json", dict(rows=periods, events=events, source=m, code=file_hash(Path(__file__)))
    )


if __name__ == "__main__":
    (cmd,) = sys.argv[1:]
    if cmd == "prepare":
        prepare()
    elif cmd == "train":
        from fit_d3 import train

        train()
    elif cmd == "jobs":
        from protocol_d3 import prepare_jobs

        prepare_jobs()
    elif cmd in ["controls", "model"]:
        from portfolio_d3 import run

        run(cmd)
    elif cmd in ["report", "verify"]:
        from results_d3 import export

        export(cmd)
    else:
        raise ValueError(cmd)
    check(not guard)
