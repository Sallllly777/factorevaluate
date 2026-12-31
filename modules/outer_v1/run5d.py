"""One common first edit and two equally funded branch nominations per period."""

import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from audit5d import Lane, decision, record
from engine5d import Engine, archived
from fe_memory.base import check, digest, file_hash, read, seal
from live5d import STATUS, bill, job, receive
from panel5d import BASE, PREV
from policy5d import Policy, court, options, packet, statistical
from wire5d import ROOT

MAIN = ("Raw", "Age", "Fixed", "E", "D")
ARM = ("R", "RM", "LM")
POLICIES = ("E", "D")
SPEC = dict(
    version="5D.1",
    primary="D",
    matched="Fixed",
    other="E",
    window=4,
    challenge=3,
    warmup=4,
    first="5C.5 registered deterministic G1",
    budget=3,
    oldest=3,
    submit="after full settlement",
    trading="5bp per side traded, 10bp stress, T+1/T+2, reset only on outer folds",
    samples=["dev", "test"],
    frozen_end="2026-11-30",
    holdout=False,
    api_max=8,
)


def design():
    files = {
        k: file_hash(Path(__file__).parent / (k + ".py"))
        for k in (
            "wire5d",
            "live5d",
            "panel5d",
            "engine5d",
            "policy5d",
            "audit5d",
            "run5d",
            "offline5d",
        )
    }
    return dict(
        settings=SPEC,
        code=files,
        inputs={s: digest(read(BASE / s / "meta.json")) for s in SPEC["samples"]},
    )


def ask(epoch, p, wait):
    path = job(epoch)
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps(p, allow_nan=False), encoding="utf8")
        temp.replace(path)
    check(read(path) == p)
    print("Proposal ready", epoch, flush=True)
    until = time.monotonic() + 1200
    while True:
        r = receive(epoch, p)
        if r:
            return r["decision"]["id"] if r["state"] == "valid" else None
        check(wait and time.monotonic() < until, "missing authorized receipt")
        if STATUS.exists():
            try:
                check(read(STATUS)["state"] != "stopped", "API stopped")
            except json.JSONDecodeError:
                pass
        time.sleep(0.7)


def save_daily(log, engine, t, name, y):
    f = engine.folds[t]
    for j, d in enumerate(range(f["first"], f["stop"])):
        day = engine.m.days
        log.append(
            dict(
                period=t,
                arm=name,
                fold=f["fold"],
                signal=str(day[d].date()),
                entry=str(day[d + 1].date()),
                valuation=str(day[d + 2].date()),
                net_bp=y["net"][j],
                gross_bp=y["gross"][j],
                traded=y["traded"][j],
                blocked_buy=int(y["up"][j]),
                blocked_sell=int(y["down"][j]),
                gross_position=y["gross_position"][j],
            )
        )


def configure(group, i, first, lane, stack, last, wait):
    pi = stack[-1]
    if i == 0 or group not in POLICIES:
        return options(pi)["retire"], "static_probe", [], None
    p, refs = packet(pi, lane.history, first, last)
    idx = statistical(p) if group == "E" else ask(i // 4, p, wait)
    if idx is None:
        return pi, "invalid", refs, digest(p)
    name = list(options(pi))[idx - 1]
    return options(pi)[name], name, refs, digest(p)


def finish(group, epoch, stack, new, trace, a, b, first):
    outcome = court(a, b, first, len(stack) > 1)
    if outcome["verdict"] == "rollback":
        stack.pop()
    elif outcome["verdict"] == "promote":
        stack.append(new)
    after = stack[-1]
    trace.update(**outcome, after=after.uid(), future=epoch < 8)
    return [
        round(outcome["delta"], 2),
        outcome["wins"],
        int(outcome["verdict"] == "promote"),
        int(outcome["verdict"] == "rollback"),
    ]


def run(args):
    check(args in (["wait"], ["replay"], ["fixed"], ["controls"]))
    wait = args == ["wait"]
    fixed = args == ["fixed"]
    controls = args == ["controls"]
    groups = MAIN[:-1] if fixed or controls else ("D",)
    if not fixed:
        seal(ROOT / "design.json", design())
    stacks = {a: [Policy()] for a in groups}
    previous = {a: [0, 0, 0, 0] for a in groups}
    lanes = {
        a: Lane()
        for a in (
            *groups,
            "Guard_R",
            "Guard_RM",
            "Guard_LM",
            "Buffer",
            "BufferTrend",
            *[f"{b}_{a}_Trend" for a in ARM for b in ("Mix", "Terminal")],
        )
    }
    rows = []
    details = []
    daily = []
    scores = []
    events = []
    nominations = []
    budget = []
    trials = {}

    def add(t, name, pack):
        row, detail, y, ranking = pack
        rows.append(row)
        details.extend(detail)
        scores.extend(ranking)
        save_daily(daily, engine, t, name, y)
        return row

    def settle(first):
        for group, (candidate, shadow, trace) in trials.items():
            if group in POLICIES and trace["epoch"] > 0:
                previous[group] = finish(
                    group,
                    trace["epoch"],
                    stacks[group],
                    candidate,
                    trace,
                    lanes[group].history[-4:],
                    shadow.history[-4:],
                    first,
                )
                events.append(trace)

    i = 0
    for sample in SPEC["samples"]:
        engine = Engine(sample)
        choices = archived(sample)
        prior = pd.read_csv(PREV / sample / "daily.csv")
        expected = {(a, t): x.net_bp.to_numpy() for (a, t), x in prior.groupby(["arm", "period"])}
        for t, f in engine.folds.items():
            if i % 4 == 0:
                settle(f["first"])
                trials = {}
                for group in groups:
                    pi = stacks[group][-1]
                    new, patch, refs, packet_id = configure(
                        group, i, f["first"], lanes[group], stacks[group], previous[group], wait
                    )
                    trace = dict(
                        arm=group,
                        epoch=i // 4,
                        effective=t,
                        base=pi.uid(),
                        candidate=new.uid(),
                        action=patch,
                        before=pi.vector(),
                        proposed=new.vector(),
                        evidence=refs,
                        digest=packet_id,
                        compared=[],
                    )
                    trials[group] = (new, deepcopy(lanes[group]), trace)
            for a in ARM if fixed or controls else ():
                current = list(engine.baseline[t][a]["stats"])
                check(len(current) == 3)
                guard = "Guard_" + a
                add(t, guard, decision(engine, t, i, lanes[guard], guard, Policy(), "Fixed", current))
                for label, parts in [
                    ("Mix_" + a + "_Trend", choices[t, a]),
                    ("Terminal_" + a + "_Trend", [(current[-1], 1.0)]),
                ]:
                    out = record(engine, t, i, lanes[label], label, parts, current)
                    check(
                        np.allclose(out[2]["net"], expected[label, t], rtol=0, atol=1e-7),
                        "drift " + label + t,
                    )
                    add(t, label, (*out, []))
                budget.append(
                    dict(
                        period=t,
                        arm="archive_" + a,
                        slots=3,
                        distinct=len(set(current)),
                        lineage=current,
                        api=0,
                    )
                )
            for label in ("Buffer", "BufferTrend") if fixed or controls else ():
                out = record(engine, t, i, lanes[label], label, [], [], label == "BufferTrend")
                check(
                    np.allclose(out[2]["net"], expected[label, t], rtol=0, atol=1e-7),
                    "drift " + label + t,
                )
                add(t, label, (*out, []))
            for group in groups:
                pi = stacks[group][-1]
                new, shadow, trace = trials[group]
                live = add(t, group, decision(engine, t, i, lanes[group], group, pi, group))
                probe, detail, dy, _ = decision(engine, t, i, shadow, group + "_probe", new, group)
                nominations.append(probe)
                if i % 4 < 3:
                    trace["compared"].append(t)
                common = live["generation"].split("|")[0]
                check(common == probe["generation"].split("|")[0])
                slots = [common, live["branch"], probe["branch"]]
                budget.append(
                    dict(
                        period=t,
                        arm=group,
                        slots=len(slots),
                        distinct=len(set(slots)),
                        lineage=slots,
                        api=int(group == "D" and i > 0 and i % 4 == 0),
                    )
                )
            print("Completed", t, "nodes", len(engine.bank.days), flush=True)
            i += 1
        engine = None
    check(i == 36)
    settle(f["stop"] + 1)
    check(len(events) == 8)
    if fixed:
        seal(BASE / "fixed.json", dict(rows=digest(rows), events=events))
        return
    if wait:
        until = time.monotonic() + 100
        while time.monotonic() < until:
            if STATUS.exists() and read(STATUS)["state"] == "finished":
                break
            time.sleep(1)
    check(design() == read(ROOT / "design.json"))
    store = dict(
        decisions=rows,
        edits=details,
        probes=nominations,
        scores=scores,
        budget=budget,
        events=events,
        daily=daily,
    )
    seal(ROOT / ("controls.json" if controls else "model.json"), store)
    if controls:
        audit = read(BASE / "fixed.json")
        check(audit == dict(rows=digest(rows), events=events))


def compile_results():
    check(design() == read(ROOT / "design.json"))
    reference = read(ROOT / "controls.json")
    check(
        read(BASE / "fixed.json")
        == dict(rows=digest(reference["decisions"]), events=reference["events"])
    )
    adaptive = read(ROOT / "model.json")
    combined = {k: reference[k] + adaptive[k] for k in reference}
    from report5d import report

    report(combined, bill())
