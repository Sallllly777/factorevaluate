"""Portable, local 5C.3 experiment dashboard. Uses no network."""

import json
from pathlib import Path

from dashboard52 import records

OUT = Path("reports/llm_v1/study53")


def main():
    report = json.loads((OUT / "report.json").read_bytes())
    online = json.loads((OUT / "online.json").read_bytes())
    arms = report["arms"] | {k: v for k, v in online.items() if k != "B0"}
    lines = {}
    for name in ("report", "online"):
        for r in records(OUT / (name + "_daily.csv")):
            if name == "online" and r["arm"] == "B0":
                continue
            lines.setdefault(r["arm"], []).append(
                [
                    r["signal"],
                    *[float(r[k]) for k in ("net_bp", "after_public_bp", "stress_net_bp", "gross_bp")],
                ]
            )
    assert all(len(lines[k]) == 479 for k in arms)
    obj = dict(
        arms=arms,
        lines=lines,
        proposals=records(OUT / "edits.csv"),
        edits=report["edits"],
        fees=report["fees"],
    )
    page = Path(__file__).with_name("viewer53.html").read_text(encoding="utf8")
    html = page.replace(
        "/*DATA*/", json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    )
    (OUT / "index.html").write_text(html, encoding="utf8")
    print("Viewer", len(arms), len(obj["proposals"]))


if __name__ == "__main__":
    main()
