import csv
import hashlib
import json
import zipfile
from pathlib import Path

from review_g import audit

M = Path(__file__).parent
O = Path("reports/governance_v1")


def rows(k):
    with (O / (k + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def main():
    data = {}
    for sample in ["hs300", "old400", "mid400", "tail400"]:
        d = {"days": [], "paths": {}}
        for v in rows("mapping"):
            if v["policy"] == "gate" and v["mode"] != "one":
                key = v["mode"]
            elif v["policy"] == "fast" and v["mode"] == "joint":
                key = "fast"
            else:
                continue
            d.setdefault(key + v["weight"], []).append(v["arm"])
            d["paths"][v["arm"]] = []
        for v in rows(sample + "_daily"):
            if v["arm"] == "anchor10":
                d["days"].append(v["signal"])
            if v["arm"] in d["paths"]:
                d["paths"][v["arm"]].append([float(v["gross_bp"]), float(v["traded"])])
        data[sample] = d
    page = (
        (M / "board_g.html")
        .read_text(encoding="utf8")
        .replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False))
    )
    (O / "index.html").write_text(page, encoding="utf8")
    for src, name in [(M / "review_g.py", "review_g.py"), (Path("docs/module5g.md"), "README.md")]:
        (O / name).write_bytes(src.read_bytes())
    files = list(json.loads((O / "manifest.json").read_bytes())) + [
        "manifest.json",
        "README.md",
        "review_g.py",
        "index.html",
        "excluded_daily.csv",
        "rollback_stress.csv",
        "rollback_events.csv",
    ]
    (O / "package.json").write_text(
        json.dumps({k: hashlib.sha256((O / k).read_bytes()).hexdigest() for k in files})
    )
    audit(O)
    with zipfile.ZipFile(O / "course-review.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k in files + ["package.json"]:
            z.write(O / k, k)
        if z.testzip():
            raise ValueError("archive")


if __name__ == "__main__":
    main()
