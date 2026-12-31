"""5D.5 portable verification using only standard Python."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

base = Path(__file__).resolve().parent
if not (base / "manifest.json").exists():
    base = Path("reports/horizon_v1")


def read(k):
    with (base / (k + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check(ok):
    if not ok:
        raise ValueError("5D.5 mismatch")


def verify():
    for name, h in json.loads((base / "manifest.json").read_text(encoding="utf8")).items():
        check(hashlib.sha256((base / name).read_bytes()).hexdigest() == h)
    for file, report in [("daily", "summary"), ("sensitivity_daily", "sensitivity")]:
        by = defaultdict(list)
        for x in read(file):
            check(x["signal"] < x["entry"] < x["valuation"])
            gross = float(x["gross_bp"])
            fee = 5 * float(x["traded"])
            check(abs(gross - fee - float(x["net_bp"])) < 1e-6)
            by[x["arm"]].append((x["signal"], gross - fee, fee))
        check(len(by) == len(read(report)))
        for r in read(report):
            tape = by[r["arm"]]
            check(tape == sorted(tape) and len(set(z[0] for z in tape)) == len(tape) == 696)
            fees = dd = peak = cum = 0.0
            annual = defaultdict(float)
            for date, pnl, fee in tape:
                annual[date[:4]] += pnl
                fees += fee
                cum += pnl
                peak = max(peak, cum)
                dd = max(dd, peak - cum)
            for k, v in dict(net=cum, dd=dd, fees=fees, stress=cum - fees, **annual).items():
                check(abs(float(r[k]) - v) < 1e-6)
        print(report, len(by), "arms x 696 days")
    for k, key in [("decisions", "asof"), ("cycles", "last"), ("forecast", "last")]:
        check(all(int(x[key]) < int(x["first"]) for x in read(k)))
    check(all(x["last"] < x["signal"] for x in read("switches")))
    check(len(read("lineage")) == 108)
    ref = [x for x in read("daily") if x["arm"] == "Base"]
    for z in read("switches"):
        prior = [float(x["net_bp"]) for x in ref if x["valuation"] < z["signal"]]
        check((len(prior) >= 120 and sum(prior[-120:]) < 0) == (z["season"] == "True"))
    print("Verified")


if __name__ == "__main__":
    verify()
