"""Offline reproduction of the ledgers. Python standard library, no API."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

base = Path(__file__).resolve().parent
if not (base / "manifest.json").exists():
    base = Path("reports/profit_v1")


def rows(k):
    with (base / (k + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(x):
    if not x:
        raise ValueError("5D.4 review failed")


def main():
    for pre in ("", "probe_", "robust_"):
        files = json.loads((base / (pre + "manifest.json")).read_text(encoding="utf8"))
        for name, h in files.items():
            check(hashlib.sha256((base / name).read_bytes()).hexdigest() == h)
        d = defaultdict(list)
        for z in rows(pre + "daily"):
            check(z["signal"] < z["entry"] < z["valuation"])
            net, gross, v = (float(z[k]) for k in ("net_bp", "gross_bp", "traded"))
            check(abs(gross - 5 * v - net) < 1e-7)
            d[z["arm"]].append((z["signal"], net, v))
        for x in rows(pre + "summary"):
            if x.get("sample", "all") != "all":
                continue
            obs = d[x["arm"]]
            check(len(obs) == len(set(a for a, _, _ in obs)) == 696 and obs == sorted(obs))
            level = peak = dd = fee = 0.0
            for _, net, v in obs:
                level += net
                peak = max(peak, level)
                dd = max(dd, peak - level)
                fee += v * 5
            for k, y in dict(net=level, fees=fee, stress=level - fee, dd=dd).items():
                check(abs(float(x[k]) - y) < 1e-6)
            if "gross" in x:
                check(abs(float(x["gross"]) - level - fee) < 1e-6)
        print(pre or "main", len(d), "arms", sum(map(len, d.values())), "days")
    check(all(int(x["last"]) < int(x["first"]) for x in rows("forecast")))
    check(all(x["asof"] < x["signal"] for x in rows("exposure")))
    check(all(int(x["latest"]) < int(x["first"]) for x in rows("decisions")))
    check(len(rows("funding")) == 37 * 108)
    print("OK")


if __name__ == "__main__":
    main()
