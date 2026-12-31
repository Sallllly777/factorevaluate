"""Closed vocabulary for 5C.1. No executable model text crosses this boundary."""

import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

CFG = json.loads(Path(__file__).with_name("pilot.json").read_text(encoding="utf-8"))
MODEL = "deepseek-flash"
PRICE = CFG["rates_per_million"][MODEL]
VERSION = "5C.1.1"
ABSTAIN = {"action": "ABSTAIN", "target": None, "support": [], "counter": [], "edit": None}
SYNTHETIC = {
    "role": "replace",
    "options": [{"id": "C1", "net": 0.45, "parent": 0.37, "votes": [1, -1, 0]}],
}


def require(ok):
    if not ok:
        raise ValueError("Protocol violation")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items))
    return obj


def parse(s):
    require(isinstance(s, (str, bytes)) and 0 < len(s) <= 65536)
    return json.loads(s, object_pairs_hook=unique, parse_constant=lambda _: require(False))


def validate(packet):
    require(set(packet) == {"role", "options"})
    role = packet["role"]
    opts = packet["options"]
    require(isinstance(opts, list) and 0 < len(opts) <= {"replace": 3, "allocate": 6, "edit": 1}[role])
    evidence = {}
    for i, x in enumerate(opts, 1):
        require(set(x) == {"id", "net", "parent", "votes"} and x["id"] == f"C{i}")
        for k in ("net", "parent"):
            v = x[k]
            if role == "replace":
                require(type(v) in (float, int) and math.isfinite(v) and v > 0)
            else:
                require(v is None)
        require(type(x["votes"]) is list and len(x["votes"]) <= 12)
        require(all(type(v) is int and v in (-1, 0, 1) for v in x["votes"]))
        evidence[x["id"]] = {f"C{i}.W{j}": v for j, v in enumerate(x["votes"], 1)}
    return evidence


def request(packet):
    validate(packet)
    role = packet["role"]
    _, inp, out = CFG["roles"][role]
    spec = {
        "replace": "KEEP or REPLACE. Only prequalified candidates. net and parent are training net deltas in bp/day vs prior and parent. If votes disagree prefer KEEP.",
        "allocate": "ALLOCATE one pair to test. Deltas unavailable.",
        "edit": "EDIT one parent root by wrapping it. edit must be [ts_mean or ts_decay_linear, window 5,10,20 or 40]. Deltas unavailable.",
    }[role]
    prompt = (
        "Return one JSON object only. "
        + spec
        + " ABSTAIN if unsure. Exactly these keys: "
        + canonical(ABSTAIN)
        + ". target must be the candidate id even for KEEP (the rejected candidate), null only on ABSTAIN. edit null except EDIT. votes are historical windows in order, +1 dual win, -1 dual loss, 0 mixed. Cite ALL +1 ids in support and ALL -1 ids in counter for target, e.g. C1.W1 for first window. No other citations. ABSTAIN uses empty lists."
    )
    body = dict(
        model=MODEL,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
        stream=False,
        max_tokens=out,
        messages=[dict(role="system", content=prompt), dict(role="user", content=canonical(packet))],
    )
    # Synthetic test only until a provider tokenizer is calibrated.
    require(len(canonical(body).encode()) + 256 <= inp)
    return body


def decision(packet, ans):
    ev = validate(packet)
    require(isinstance(ans, dict) and set(ans) == set(ABSTAIN))
    if ans == ABSTAIN:
        return ABSTAIN.copy()
    action, target = ans["action"], ans["target"]
    require(
        action
        in {"replace": ("KEEP", "REPLACE"), "allocate": ("ALLOCATE",), "edit": ("EDIT",)}[
            packet["role"]
        ]
        and target in ev
    )
    for field, sign in [("support", 1), ("counter", -1)]:
        require(
            type(ans[field]) is list
            and sorted(ans[field]) == sorted(k for k, v in ev[target].items() if v == sign)
        )
    if action == "EDIT":
        require(type(ans["edit"]) is list and len(ans["edit"]) == 2)
        op, n = ans["edit"]
        require(op in ("ts_mean", "ts_decay_linear") and type(n) is int and n in (5, 10, 20, 40))
    else:
        require(ans["edit"] is None)
    return ans


def usage(obj):
    a, b, c, d, e = [
        obj[k]
        for k in [
            "prompt_tokens",
            "prompt_cache_hit_tokens",
            "prompt_cache_miss_tokens",
            "completion_tokens",
            "total_tokens",
        ]
    ]
    r = (obj.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    require(
        all(type(x) is int and x >= 0 for x in (a, b, c, d, e, r))
        and a == b + c
        and e == a + d
        and r <= d
        and a > 0
    )
    return dict(hit=b, miss=c, output=d, reasoning=r)


def accrual(u, band):
    miss, out = map(Decimal, PRICE[band])
    hit = Decimal({"peak": "0.04", "offpeak": "0.02"}[band])
    return (hit * u["hit"] + miss * u["miss"] + out * u["output"]) / Decimal(1000000)


def reserve(role):
    _, a, b = CFG["roles"][role]
    return a + b, int(accrual(dict(hit=0, miss=a, output=b), "peak") * 1000000)
