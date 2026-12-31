"""Static, fail-closed adapter for reviewed ta_cn return expressions. No external code execution."""

import re
from collections import Counter
from pathlib import Path

from .cn_fields import SPEC, task_for
from .hs300 import FORM, read, write
from .models import TaskSpec

INVENTORY = Path("design/gtja191_v1.json")
TOKEN_MAP = {
    "OPEN": "open",
    "CLOSE": "close",
    "HIGH": "high",
    "LOW": "low",
    "AMOUNT": "amount",
    "VOLUME": "volume",
    "VWAP": "daily_vwap_proxy",
    "RET": "returns",
    "SUM": "ts_sum",
    "DELAY": "delay",
    "RANK": "cs_rank",
    "MEAN": "ts_mean",
    "STD": "ts_std",
    "ABS": "abs",
    "CORR": "ts_corr",
    "DELTA": "delta",
    "TSMAX": "ts_max",
    "TSMIN": "ts_min",
    "TSRANK": "ts_rank",
    "DECAYLINEAR": "ts_decay_linear",
    "LOGVOLUME": "log_volume",
    "DAYRET": "intraday_return",
}


def adapt(s):
    # Preserve the original rounding order. A same-day ratio is invariant to the QFQ anchor.
    s = s.replace("LOG(VOLUME)", "LOGVOLUME").replace("((CLOSE-OPEN)/OPEN)", "DAYRET")
    if not re.fullmatch(r"[A-Z0-9(),+*/.\-]+", s):
        raise ValueError("conditional or non-arithmetic syntax")
    unknown = set(re.findall("[A-Z]+", s)) - TOKEN_MAP.keys()
    if unknown:
        raise ValueError("unmapped: " + ",".join(sorted(unknown)))
    return re.sub("[A-Z]+", lambda m: TOKEN_MAP[m[0]], s).replace("(-1*", "(-")


def audit():
    items = read(INVENTORY)["items"]
    if [i["id"] for i in items] != list(range(1, 192)):
        raise ValueError("GTJA roster mismatch")
    task = task_for(TaskSpec(**read(Path("reports/m3_task.json"))))
    cn = read(SPEC)
    seen = {task.compile(f).root.digest: k for k, f in read(FORM).items()}
    results = []
    for item in items:
        i = item["id"]
        row = {k: v for k, v in item.items() if k != "expression"}
        results.append(row)
        if item["external"]:
            row["status"] = "extra_series"
        elif item["review"]:
            row["status"] = "notation_or_stub"
        elif "expression" not in item:
            row["status"] = "manual_alignment"
        else:
            try:
                formula = adapt(item["expression"])
                plan = task.compile(formula)
            except (ValueError, TypeError, SyntaxError) as exc:
                row.update(status="needs_adapter", detail=str(exc))
                continue
            key = plan.root.digest
            row.update(
                status="static_only", history=plan.root.history, existing=seen.get(key), digest=key
            )
            if i in (1, 2):
                alias = f"CN{i + 10}"
                if key != task.compile(cn[alias]["formula"]).root.digest:
                    raise ValueError("Reviewed GTJA translation drift")
                row.update(status="implemented", alias=alias)
            seen.setdefault(key, "GTJA" + str(i))
    if [r["id"] for r in results if r["status"] == "implemented"] != [1, 2]:
        raise ValueError("GTJA seeds missing")
    return {"counts": dict(Counter(r["status"] for r in results)), "items": results}


if __name__ == "__main__":
    result = audit()
    write(Path("reports/gtja191_audit.json"), result)
    print(result["counts"])
