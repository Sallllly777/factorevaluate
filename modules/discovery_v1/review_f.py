"""Python 3.10+. Audit anonymous daily ledgers in the teaching bundle without vendor data."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def need(b):
    if not b:
        raise ValueError("ledger mismatch")


def verify(root):
    def load(k):
        return json.loads((root / (k + ".json")).read_bytes())

    def rows(k):
        with (root / (k + ".csv")).open(encoding="utf8", newline="") as f:
            yield from csv.DictReader(f)

    def close(x, y):
        need(math.isclose(float(x), float(y), abs_tol=1e-6))

    for manifest in (
        load("manifest"),
        {k + ".csv": v for k, v in load("post")["files"].items()},
        load("package"),
    ):
        for k, h in manifest.items():
            need(Path(k).name == k and hashlib.sha256((root / k).read_bytes()).hexdigest() == h)
    results = {}
    for sample, n in [("hs300", 696), ("new400", 358), ("exclusion", 358)]:
        acc = defaultdict(list)
        for v in rows(sample + "_daily"):
            need(v["signal"] < v["entry"] < v["valuation"])
            close(float(v["gross_bp"]) - 5 * float(v["traded"]), v["net_bp"])
            acc[v["arm"]].append(v)
        need(len(acc) == 18)
        for name, data in acc.items():
            need(len(data) == n and len(set(x["signal"] for x in data)) == n)
            net = peak = dd = fees = 0.0
            for x in data:
                net += float(x["net_bp"])
                fees += 5 * float(x["traded"])
                peak = max(peak, net)
                dd = max(dd, peak - net)
            results[sample, name] = (net, dd, fees)
    for v in rows("summary"):
        net, dd, fees = results[v["sample"], v["arm"]]
        for k, x in [("net", net), ("dd", dd), ("fee", fees), ("stress", net - fees)]:
            close(x, v[k])
    for v in rows("exclusion"):
        net, dd, _ = results["exclusion", v["arm"]]
        close(net, v["net"])
        close(dd, v["dd"])
    for k in ["paired", "ablation"]:
        for v in rows(k):
            close(results[v["sample"], v["arm"]][0] - results[v["sample"], v["against"]][0], v["delta"])
    for k, x in [("anchor10", 2282.67), ("anchor25", 2583.37)]:
        close(round(results["hs300", k][0], 2), x)
    need(all(v["known"] < v["day"] and int(v["slots"]) == 3 for v in rows("decisions")))
    records = load("learning")
    for i, v in enumerate(records):
        hist = defaultdict(list)
        for u in records[:i]:
            g = u["groups"]["evolve"]
            for fam, rewards in zip(g["families"], g["reward"][1:], strict=True):
                xs = [x for d, x in zip(g["marks"], rewards, strict=True) if d < v["day"]]
                if xs:
                    hist[fam].append(sum(xs) / len(xs))
        need(set(hist) == {r[0] for r in v["memory"]})
        for fam, n, avg, win in v["memory"]:
            h = hist[fam]
            need(len(h) == n)
            close(round(sum(h) / n, 3), avg)
            close(round(sum(x > 0 for x in h) / n, 3), win)
    bill = load("billing")
    need(bill["calls"] == 47 and float(bill["tariff_cny"]) < 0.44)
    close(
        sum(
            (int(x["hit"]) * 0.02 + int(x["miss"]) + int(x["output"]) * 4) / 1e6
            for x in bill["by_arm"].values()
        ),
        bill["tariff_cny"],
    )
    print("PASS: 54 paths, daily costs, drawdowns, paired changes, 16 memory cutoffs, 47-call accrual.")


if __name__ == "__main__":
    p = Path(__file__).resolve().parent
    verify(p if (p / "manifest.json").exists() else Path("reports/discovery_v1"))
