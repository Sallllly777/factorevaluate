"""Fixed-schema outer proposals. No market, file or tool access in the model request."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("modules/llm_v1").resolve()))
from ledger import Book
from protocol import MODEL, canonical, require

VERSION = "5D.1"
CAP = 8
ROOT = Path(".local/outer_v1/round1")
DB = ROOT / "decisions.sqlite3"
RUN = "outer-5d1"
SYSTEM = """Pick one policy patch for an equity factor researcher. Goal: improve NET portfolio return vs buffered trend while avoiding harmful reuse. Judge on subsequent data. Rows oldest first are settled episodes [realized net lift vs keep, lift from including old sleeves, number old, total deployed, lift of proposed child vs direct parent, lift vs portfolio, false rejection count, worst loss from an accepted sleeve]. Lifts in bp. Empty deployments give zero. Config = [parent quality weight percent (rest descendant track record), maximum reuse age in periods, memory half-life periods, admission hurdle in tenths of bp/day, state weight percent]. Patches are numbered 1-based; choose one next config, no other changes. Each is a bounded transfer of parent weight plus a possible adjustment to retrieval and hurdle. Prefer generalizable gains to one-off spikes. Previous test [challenger minus incumbent bp, number of wins, promoted flag, rolled back flag]. Return JSON only with one key id (integer)."""


def vector(x, n):
    require(
        type(x) is list and len(x) == n and all(type(v) in (int, float) and abs(v) <= 10000 for v in x)
    )


def build(p):
    require(
        type(p) is dict
        and set(p) == {"role", "config", "options", "episodes", "previous"}
        and p["role"] == "allocate"
    )
    require(type(p["episodes"]) is list and 1 <= len(p["episodes"]) <= 6)
    for x in p["episodes"]:
        vector(x, 8)
    vector(p["previous"], 4)
    require(type(p["options"]) is list and 2 <= len(p["options"]) <= 6)
    for row in [p["config"], *p["options"]]:
        vector(row, 5)
        require(
            all(
                type(v) is int and low <= v <= high
                for v, (low, high) in zip(
                    row, [(30, 80), (0, 3), (1, 8), (0, 15), (0, 100)], strict=True
                )
            )
        )
        require(abs(row[0] - p["config"][0]) <= 10)
    body = dict(
        model=MODEL,
        messages=[
            dict(role="system", content=SYSTEM),
            dict(role="user", content=canonical({k: v for k, v in p.items() if k != "role"})),
        ],
        max_tokens=256,
        stream=False,
        temperature=0,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
    )
    require(len(canonical(body).encode()) + 128 <= 2000)
    return body


def interpret(p, obj):
    require(
        type(obj) is dict
        and set(obj) == {"id"}
        and type(obj["id"]) is int
        and 1 <= obj["id"] <= len(p["options"])
    )
    return obj


class Editor(Book):
    template = VERSION
    build = staticmethod(build)
    interpret = staticmethod(interpret)

    def quota(self, role):
        require(role == "allocate")
        return CAP
