"""Build an offline viewer directly from sealed replay outputs."""

import csv
import json
from pathlib import Path

BASE = Path("reports/llm_v1/study52")


def records(path):
    with path.open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def main():
    stage = "score" if (BASE / "score.json").is_file() else "cases"
    summary = json.loads((BASE / (stage + ".json")).read_bytes())
    daily = {}
    for r in records(BASE / (stage + "_daily.csv")):
        daily.setdefault(r["arm"], []).append(
            [
                r["signal"],
                *[float(r[k]) for k in ("net_bp", "after_public_bp", "stress_net_bp", "gross_bp")],
            ]
        )
    obj = dict(
        report=summary,
        daily=daily,
        picks=records(BASE / (stage + "_picks.csv")),
        cases=records(BASE / "cases.csv"),
    )
    template = Path(__file__).with_name("viewer52.html").read_text(encoding="utf8")
    page = template.replace(
        "/*PAYLOAD*/",
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c"),
    )
    (BASE / "index.html").write_text(page, encoding="utf8")
    print(stage, len(obj["cases"]), list(daily))


if __name__ == "__main__":
    main()
