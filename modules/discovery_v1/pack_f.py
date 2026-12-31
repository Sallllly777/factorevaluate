"""Build a data-minimal offline teaching archive."""

import csv
import hashlib
import json
import zipfile
from pathlib import Path

from review_f import verify

O = Path("reports/discovery_v1")
M = Path(__file__).parent


def dump(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def main():
    data = {}
    for sample in ["hs300", "new400", "exclusion"]:
        d = {"dates": []}
        with (O / (sample + "_daily.csv")).open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                if r["arm"] == "anchor10":
                    d["dates"].append(r["signal"])
                d.setdefault(r["arm"], []).append([float(r["gross_bp"]), float(r["traded"])])
        data[sample] = d
    logs = json.loads((O / "learning.json").read_bytes())
    safe = [{k: x[k] for k in ["day", "known", "selected"]} for x in logs]
    # The only variable display strings are compiled trees, method labels and dates.
    page = (
        (M / "classroom.html")
        .read_text(encoding="utf8")
        .replace("__DATA__", dump(data))
        .replace("__LOG__", dump(safe).replace("<", "\\u003c"))
    )
    (O / "index.html").write_text(page, encoding="utf8")
    for source, name in [
        (M / "review_f.py", "review_f.py"),
        (Path("docs/module5f.md"), "README.md"),
        (Path("docs/defense5f.md"), "答辩提纲.md"),
    ]:
        (O / name).write_bytes(source.read_bytes())
    names = (
        list(json.loads((O / "manifest.json").read_bytes()))
        + [
            k + ".csv"
            for k in ["matched", "hybrid", "changes", "ablation", "exclusion", "exclusion_daily"]
        ]
        + ["manifest.json", "post.json", "README.md", "答辩提纲.md", "review_f.py", "index.html"]
    )
    (O / "package.json").write_text(
        dump({k: hashlib.sha256((O / k).read_bytes()).hexdigest() for k in names}), encoding="utf8"
    )
    verify(O)
    with zipfile.ZipFile(O / "course-review.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k in names + ["package.json"]:
            z.write(O / k, k)
        if z.testzip():
            raise ValueError("zip integrity")


if __name__ == "__main__":
    main()
