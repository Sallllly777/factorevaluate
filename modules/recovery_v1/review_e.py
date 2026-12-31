"""Standard-library verification, does not require quotes or project code."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def check(b, k):
    if not b:
        raise ValueError(k)


def audit(root):
    def records(name):
        with (root / (name + ".csv")).open(encoding="utf8", newline="") as f:
            yield from csv.DictReader(f)

    for name, h in json.loads((root / "manifest.json").read_text(encoding="utf8")).items():
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == h, name)
    for name, h in json.loads((root / "satellite_manifest.json").read_text(encoding="utf8")).items():
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == h, name)
    totals = defaultdict(float)
    for row in records("satellite_daily"):
        val = float(row["gross"]) - float(row["fee"])
        check(abs(val - float(row["net"])) < 1e-6, row["arm"])
        totals[row["sample"], row["arm"]] += val
    check(len(totals) == 16, "satellite count")
    for row in records("satellite"):
        check(abs(totals[row["sample"], row["arm"]] - float(row["net"])) < 1e-6, row["arm"])
    results = {}
    for sample, n, periods in [("old", 696, 36), ("dec", 17, 1), ("csi500", 318, 17)]:
        sig = list(records(sample + "_signals"))
        check(len(sig) == n and all(s["known"] < s["signal"] for s in sig), sample)
        daily = defaultdict(list)
        for row in records(sample + "_daily"):
            check(row["signal"] < row["entry"] < row["valuation"], sample)
            net = float(row["net_bp"])
            check(abs(net - float(row["gross_bp"]) + 5 * float(row["traded"])) < 1e-6, sample)
            daily[row["arm"]].append((row["signal"], net))
        budget = defaultdict(int)
        for r in records(sample + "_decisions"):
            check(int(r["latest"]) < int(r["first"]), sample)
            budget[r["arm"]] += int(r["slots"])
        check(len(daily) == 61, sample)
        for k, x in daily.items():
            check([s["signal"] for s in sig] == [s for s, v in x], k)
            check(budget[k] == (0 if k == "base" else 3 * periods), k)
            net = peak = dd = 0
            for _, v in x:
                net += v
                peak = max(net, peak)
                dd = max(dd, peak - net)
            results[sample, k] = (net, dd)
    for r in records("summary"):
        val = results[r["sample"], r["arm"]]
        check(
            all(
                math.isclose(float(r[k]), v, abs_tol=1e-6)
                for k, v in zip(("net", "dd"), val, strict=True)
            ),
            r["arm"],
        )
    for r in records("pairs"):
        delta = results[r["sample"], r["arm"]][0] - results[r["sample"], r["control"]][0]
        check(abs(delta - float(r["delta"])) < 1e-6, r["arm"])
    for k, v in [("champ_fixed_cash", 1887.81), ("lm_fixed_cash", 2079.67)]:
        check(round(results["old", k][0], 2) == v, k)
    print("Verified", len(results), "strategy/sample ledgers and paired net changes")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    audit(folder if (folder / "manifest.json").exists() else Path("reports/recovery_v1"))
