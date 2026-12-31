"""Portable Python 3.10+ check of the 5G ledgers and decision dates."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def check(ok):
    if not ok:
        raise ValueError("5G mismatch")


def audit(root):
    def records(name):
        with (root / (name + ".csv")).open(encoding="utf8", newline="") as fp:
            yield from csv.DictReader(fp)

    def load(k):
        return json.loads((root / (k + ".json")).read_bytes())

    def same(x, y):
        check(math.isclose(float(x), float(y), abs_tol=1e-6))

    for manifest in ("manifest", "package"):
        for k, h in load(manifest).items():
            check(Path(k).name == k and hashlib.sha256((root / k).read_bytes()).hexdigest() == h)
    mapping = list(records("mapping"))
    totals = {}
    n = 0
    for pool in ["hs300", "old400", "mid400", "tail400"]:
        paths = defaultdict(list)
        for row in records(pool + "_daily"):
            check(row["signal"] < row["entry"] < row["valuation"])
            same(row["net_bp"], float(row["gross_bp"]) - 5 * float(row["traded"]))
            paths[row["arm"]].append(row)
        dates = [r["signal"] for r in paths["anchor10"]]
        check(len(dates) == len(set(dates)) == (696 if pool == "hs300" else 358))
        for p in paths.values():
            check([r["signal"] for r in p] == dates)
        n += len(paths)
        for row in records("summary"):
            if row["sample"] != pool:
                continue
            mode, policy, w = row["mode"], row["policy"], row["w"]
            keys = [
                v["arm"] for v in mapping if (v["mode"], v["policy"], v["weight"]) == (mode, policy, w)
            ]
            check(len(keys) == int(row["draws"]))
            net = peak = dd = fees = 0.0
            for i in range(len(dates)):
                net += sum(float(paths[k][i]["net_bp"]) for k in keys) / len(keys)
                fees += 5 * sum(float(paths[k][i]["traded"]) for k in keys) / len(keys)
                peak = max(peak, net)
                dd = max(dd, peak - net)
            for k, x in [
                ("net", net),
                ("dd", dd),
                ("fees", fees),
                ("stress", net - fees),
                ("stress15", net - 2 * fees),
            ]:
                same(row[k], x)
            totals[pool, mode, policy, w] = net
    for row in records("summary"):
        k = row["sample"], row["mode"], row["policy"], row["w"]
        same(row["delta"], totals[k] - totals[k[0], row["reference"], "fixed", k[3]])
    for pool, m, w, ref in [
        ("hs300", "rule", "10", 2292.33),
        ("hs300", "rule", "25", 2629.43),
        ("old400", "memory", "10", 96.31),
    ]:
        same(round(totals[pool, m, "fixed", w], 2), ref)
    decisions = list(records("decisions"))
    check(all(v["known"] < v["day"] and int(v["used"]) <= int(v["slots"]) == 3 for v in decisions))
    for v in records("rollback_stress"):
        same(float(v["rollback"]) - float(v["hold"]), v["delta"])
    bill = load("billing")
    check(bill["calls"] == 45 and bill["valid"] == 33 and bill["formulas"] == 54)
    same(
        sum((v["hit"] * 0.02 + v["miss"] + 4 * v["output"]) / 1e6 for v in bill["by_arm"].values()),
        bill["tariff_cny"],
    )
    print(
        "PASS", n, "executed paths", len(totals), "summaries", len(decisions), "decision slots checked"
    )


if __name__ == "__main__":
    folder = Path(__file__).parent
    audit(folder if (folder / "manifest.json").exists() else Path("reports/governance_v1"))
