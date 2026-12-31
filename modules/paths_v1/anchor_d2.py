"""Diagnostic only. Send no requests. Always execute the numeric prompt example."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("tools").resolve()))
sys.path.insert(0, str(Path("modules/llm_v1").resolve()))
from offline_guard import install

if __name__ == "__main__":
    guard = install()

from compact_d2 import decode
from study_d2 import (
    DEST,
    Engine,
    Lane,
    Policy,
    Route,
    check,
    decision,
    file_hash,
    init,
    overlay,
    save_daily,
    seal,
)


def run():
    actor = Lane()
    state = {}
    store = init()
    i = 0
    for sample in ("dev", "test"):
        eng = Engine(sample)
        for t in eng.folds:
            route = Route(eng, t, i, actor, "Example")
            current, trace = route.run(decode(route.packet(), {"id": 23451}))
            trace.update(model_valid=False, route_id=23451)
            row, detail, y, scores = decision(eng, t, i, actor, "Example", Policy(), "Fixed", current)
            store["routes"].append(trace)
            store["decisions"].append(row)
            store["scores"].extend(scores)
            store["edits"].extend(detail)
            save_daily(store["daily"], eng, t, "Example", y)
            x, z = overlay(eng, row, state)
            store["decisions"].append(x)
            save_daily(store["daily"], eng, t, "Example_X", z)
            i += 1
        del eng
    check(i == 36)
    store["code"] = file_hash(Path(__file__))
    seal(DEST / "anchor.json", store)


if __name__ == "__main__":
    run()
    check(not guard)
