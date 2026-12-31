"""Transport change only. Reuse the frozen search and trading protocol."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("tools").resolve()))
from offline_guard import install

if __name__ == "__main__":
    guard = install()
import json
import time

import study_d2 as original
from compact_d2 import ROOT as DEST
from compact_d2 import build, decode
from live_compact import STATUS, job, receive
from study_d2 import (
    Engine,
    Lane,
    Policy,
    Route,
    check,
    decision,
    file_hash,
    init,
    overlay,
    read,
    save_daily,
    seal,
)


def design():
    old = original.design()
    check(old == read(original.DEST / "design.json"))
    return dict(
        original=old,
        version="compact",
        code={
            k: file_hash(Path(__file__).with_name(k + ".py"))
            for k in ["compact_d2", "live_compact", "second_d2"]
        },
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


def run(wait):
    DEST.mkdir(exist_ok=True, parents=True)
    seal(DEST / "design.json", design())
    store = init()
    actor = Lane()
    costs = {}
    i = 0
    for sample in ("dev", "test"):
        eng = Engine(sample)
        for t in eng.folds:
            route = Route(eng, t, i, actor, "LLM")
            p = dict(route.packet(), role="allocate")
            build(p)
            obj = request(i + 1, p, wait)
            plan = decode(p, obj) if obj else None
            current, trace = route.run(plan)
            trace.update(route_id=obj["id"] if obj else None)
            row, detail, y, scores = decision(eng, t, i, actor, "LLM", Policy(), "Fixed", current)
            store["routes"].append(trace)
            store["decisions"].append(row)
            store["scores"].extend(scores)
            store["edits"].extend(detail)
            save_daily(store["daily"], eng, t, "LLM", y)
            extra, yx = overlay(eng, row, costs)
            store["decisions"].append(extra)
            save_daily(store["daily"], eng, t, "LLM_X", yx)
            i += 1
            print(i, t, trace["route_id"], flush=True)
        del eng
    check(i == 36 and read(DEST / "design.json") == design())
    seal(DEST / "model.json", store)


if __name__ == "__main__":
    check(sys.argv[1:] in (["wait"], ["replay"]))
    run(sys.argv[1] == "wait")
    check(not guard)
