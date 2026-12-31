"""Post-run capacity diagnostic. Share three distinct candidates, never query a model."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("tools").resolve()))
from offline_guard import install

if __name__ == "__main__":
    guard = install()
from copy import deepcopy

import offline5d  # noqa: F401
import pandas as pd
from audit5d import Lane, decision
from engine5d import Engine
from fe_memory.base import check, file_hash, read, seal
from panel5d import OUT
from policy5d import Policy, choose, propose, visible
from report57 import paired
from run5d import configure, design, finish, save_daily
from wire5d import ROOT


def slate(engine, t, i, pi, lane):
    f = engine.folds[t]
    first = next(iter(engine.baseline[t]["R"]["stats"]))
    child, rank = propose(engine, t, i, pi, first, lane.queue, visible(lane.evidence, f["first"]))
    parents = sorted(rank, key=rank.get, reverse=True)
    parent = parents[1] if len(parents) > 1 else parents[0]
    used = parent.split("/")[1:]
    if len(parents) == 1:
        used.append(child.split("/")[-1])
    extra = parent + "/" + choose(engine.bank.info(parent, f["search"]), used, [])
    check(len({first, child, extra}) == 3)
    return [first, child, extra]


def run():
    check(design() == read(ROOT / "design.json"))
    daily = []
    rows = []
    probes = []
    events = []
    groups = ("WideFixed", "WideE")
    lanes = {k: Lane() for k in groups}
    stacks = {k: [Policy()] for k in groups}
    last = [0, 0, 0, 0]
    new = event = shadow = None
    i = 0
    for sample in ("dev", "test"):
        eng = Engine(sample)
        for t, f in eng.folds.items():
            if i % 4 == 0:
                if i >= 8:
                    check(new is not None and event is not None and shadow is not None)
                    last = finish(
                        "E",
                        i // 4 - 1,
                        stacks["WideE"],
                        new,
                        event,
                        lanes["WideE"].history[-4:],
                        shadow.history[-4:],
                        f["first"],
                    )
                shadow = deepcopy(lanes["WideE"])
                new, action, refs, uid = configure(
                    "E", i, f["first"], shadow, stacks["WideE"], last, False
                )
                event = dict(
                    epoch=i // 4,
                    effective=t,
                    action=action,
                    evidence=refs,
                    digest=uid,
                    compared=[],
                    before=stacks["WideE"][-1].vector(),
                    proposed=new.vector(),
                )
                if i:
                    events.append(event)
            for k in groups:
                pi = stacks[k][-1]
                current = slate(eng, t, i, pi, lanes[k])
                d, _, y, _ = decision(eng, t, i, lanes[k], k, pi, "Fixed", current)
                rows.append(d)
                save_daily(daily, eng, t, k, y)
                if k == "WideE":
                    probes.append(decision(eng, t, i, shadow, "trial", new, "Fixed", current)[0])
                    if i % 4 < 3:
                        event["compared"].append(t)
            i += 1
        del eng
    finish(
        "E",
        8,
        stacks["WideE"],
        new,
        event,
        lanes["WideE"].history[-4:],
        shadow.history[-4:],
        f["stop"] + 1,
    )
    check(i == 36 and len(events) == 8)
    seal(
        ROOT / "width_checked.json",
        dict(decisions=rows, probes=probes, events=events, daily=daily, code=file_hash(Path(__file__))),
    )
    path = OUT / "diagnostic"
    path.mkdir(exist_ok=True, parents=True)
    for name, v in [("decisions", rows), ("daily", daily), ("events", events), ("probes", probes)]:
        pd.DataFrame(v).to_csv(path / (name + ".csv"), index=False)
    data = pd.concat([pd.read_csv(OUT / "daily.csv"), pd.DataFrame(daily)])
    results = []
    for sample, sel in [
        ("all", data),
        ("dev", data[data.signal < "2026"]),
        ("late", data[data.signal >= "2026"]),
    ]:
        series = {k: g.set_index("signal") for k, g in sel.groupby("arm")}
        for a, b in [
            ("WideFixed", "Fixed"),
            ("WideE", "WideFixed"),
            ("WideE", "BufferTrend"),
            ("WideE", "Mix_R_Trend"),
        ]:
            results.append(
                dict(
                    sample=sample,
                    arm=a,
                    ref=b,
                    net=series[a].net_bp.sum(),
                    **paired(series[a], series[b]),
                )
            )
    pd.DataFrame(results).to_csv(path / "pairs.csv", index=False)
    print(pd.DataFrame(results).round(2).to_string(index=False))
    print(pd.DataFrame(events)[["action", "delta", "verdict"]])


if __name__ == "__main__":
    run()
    check(not guard)
