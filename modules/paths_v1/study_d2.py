"""Offline driver. The only communication channel is the sealed numeric packet queue."""

import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(p).resolve())
    for p in ("tools", "src", "modules/outer_v1", "modules/llm_v1", "modules/memory_v1/src")
]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
import json
import time

from audit5d import Lane, decision
from engine5d import Engine
from execution_d2 import overlay
from fe_memory.base import check, digest, file_hash, read, seal
from live_d2 import STATUS, job, receive
from policy5d import Policy
from route_d2 import Route
from run5d import design as prior_design
from run5d import save_daily
from wire5d import ROOT
from wire_d2 import CAP
from wire_d2 import ROOT as DEST

OUT = Path("reports/paths_v1")
BASE = (
    "WideFixed",
    "WideE",
    "Fixed",
    "Buffer",
    "BufferTrend",
    "Mix_R_Trend",
    "Mix_RM_Trend",
    "Mix_LM_Trend",
    "Terminal_R_Trend",
    "Terminal_RM_Trend",
    "Terminal_LM_Trend",
)
GROUPS = ("Plain", "Diverse", "Value", "LLM")


def design():
    check(prior_design() == read(ROOT / "design.json"))
    return dict(
        primary="LLM_X",
        against=["WideFixed_X", "Value_X", "WideFixed", "Mix_R_Trend", "Mix_RM_Trend"],
        groups=list(GROUPS),
        reference=list(BASE),
        budget="3 evaluations per period, 36 periods, one shared G1, 2 conditional steps, 3 period cooldown except G1 and Plain",
        fee="5 bp per side; 10 stress",
        cost="two signal days equal weight, eligible inventory only, cap each side to target",
        seen=True,
        api=CAP,
        files={
            k: file_hash(Path(__file__).with_name(k + ".py"))
            for k in ["route_d2", "execution_d2", "wire_d2", "live_d2", "study_d2"]
        },
        legacy=digest(prior_design()),
        inputs={k: file_hash(ROOT / k) for k in ["controls.json", "width_checked.json"]},
    )


def request(i, p, wait):
    f = job(i)
    f.parent.mkdir(exist_ok=True, parents=True)
    if not f.exists():
        check(wait)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(p, allow_nan=False), encoding="utf8")
        tmp.replace(f)
    check(read(f) == p)
    until = time.monotonic() + 1500
    while True:
        r = receive(i, p)
        if r:
            return r["decision"] if r["state"] == "valid" else None
        check(wait and time.monotonic() < until, "Missing receipt")
        if STATUS.exists():
            try:
                check(read(STATUS)["state"] != "stopped", "client stopped")
            except json.JSONDecodeError:
                pass
        time.sleep(0.6)


def init():
    return {x: [] for x in ("daily", "decisions", "routes", "scores", "edits")}


def source():
    result = init()
    for name in ("controls", "width_checked"):
        data = read(ROOT / (name + ".json"))
        for k in ["decisions", "daily"]:
            result[k].extend(x for x in data[k] if x["arm"] in BASE)
    return result


def run(kind):
    check(kind in ("ref", "rule", "wait", "replay", "smoke"))
    mode = "model" if kind in ("wait", "replay") else kind
    groups = {"rule": GROUPS[:-1], "smoke": GROUPS, "model": ["LLM"], "ref": []}[mode]
    if mode != "smoke":
        DEST.mkdir(exist_ok=True, parents=True)
        seal(DEST / "design.json", design())
    store = source() if mode == "ref" else init()
    originals = {(r["arm"], r["period"]): r for r in store["decisions"]}
    actors = {a: Lane() for a in groups}
    costs = {}
    i = 0
    for sample in ("dev", "test"):
        eng = Engine(sample)
        for t in eng.folds:
            for name in BASE if mode == "ref" else groups:
                if mode == "ref":
                    row = originals[name, t]
                else:
                    actor = actors[name]
                    route = Route(eng, t, i, actor, name)
                    packet = route.packet()
                    plan = None
                    if name == "LLM":
                        plan = (
                            {"try": [1, 2], "continue": 3, "switch": [2, 1]}
                            if mode == "smoke"
                            else request(i + 1, packet, kind == "wait")
                        )
                    current, trace = route.run(plan)
                    row, detail, y, scores = decision(
                        eng, t, i, actor, name, Policy(), "Fixed", current
                    )
                    store["routes"].append(trace)
                    store["decisions"].append(row)
                    store["scores"].extend(scores)
                    store["edits"].extend(detail)
                    save_daily(store["daily"], eng, t, name, y)
                extra, yx = overlay(eng, row, costs)
                store["decisions"].append(extra)
                save_daily(store["daily"], eng, t, name + "_X", yx)
            i += 1
            print(mode, t, len(eng.bank.days), flush=True)
            if mode == "smoke" and i == 3:
                return
        del eng
    check(i == 36 and read(DEST / "design.json") == design())
    seal(DEST / (mode + ".json"), store)


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    if action in ("report", "verify"):
        from report_d2 import compile_report

        compile_report(action)
    else:
        run(action)
    check(not guard)
