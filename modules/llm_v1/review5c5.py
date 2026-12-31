"""Portable audit for the delivered aggregate ledgers. Standard library only."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from dashboard5c5 import load, page
from diagnose5c5 import analyze

ROOT = Path(__file__).resolve().parents[2] / "reports/llm_v1/study5c5"


def check(x):
    if not x:
        raise ValueError("5C.5 delivery reconciliation failed")


def same(x, y):
    check(math.isclose(float(x), float(y), abs_tol=1e-6, rel_tol=1e-8))


def audit(s):
    folder = ROOT / s
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for k, v in manifest["files"].items():
        check(hashlib.sha256((folder / k).read_bytes()).hexdigest() == v)

    def get(name):
        with (folder / (name + ".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    ledger = defaultdict(dict)
    periods = defaultdict(lambda: defaultdict(float))
    for r in get("daily"):
        key = r["signal"]
        arm = r["arm"]
        check(key < r["entry"] < r["valuation"] and key not in ledger[arm])
        same(float(r["gross_bp"]) - 5 * float(r["traded"]), r["net_bp"])
        ledger[arm][key] = float(r["net_bp"])
        periods[r["period"]][arm] += float(r["net_bp"])
    days = ledger["Buffer"]
    check(len(days) == (479 if s == "dev" else 217) and len(ledger) == 39)
    check(all(list(days) == list(row) for row in ledger.values()))
    total = {k: sum(v.values()) for k, v in ledger.items()}
    for r in get("summary"):
        k = r["arm"]
        same(r["net"], total[k])
        same(r["stress"], 2 * total[k] - float(r["gross"]))
        h = dd = val = 0.0
        for net in ledger[k].values():
            val += net
            h = max(h, val)
            dd = max(dd, h - val)
        same(dd, r["maxdd"])
    for r in get("pairs"):
        a, b = r["arm"], r["control"]
        same(r["delta"], total[a] - total[b])
        delta = [p[a] - p[b] for p in periods.values()]
        same(sum(delta) - max(delta), r["without_best"])
        check(sum(x > 1e-7 for x in delta) == int(r["wins"]))
    print(s, len(days), "days", len(ledger), "paths", len(periods), "periods. Ledger reconciled.")
    return days


if __name__ == "__main__":
    if not ROOT.samefile(Path("reports/llm_v1/study5c5")):
        raise SystemExit("Run from factor_evolution project root")
    d = audit("dev")
    t = audit("test")
    check(max(d) < min(t))
    for s in ["dev", "test"]:
        analyze(s)
    data = {s: load(s) for s in ["dev", "test"]}
    (ROOT / "index.html").write_text(
        page.replace("DATASET", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")),
        encoding="utf8",
    )
