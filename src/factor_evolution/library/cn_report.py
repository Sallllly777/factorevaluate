"""Reconcile the published research archive and build the standalone CN36 diagnostic."""

import json
from html import escape
from pathlib import Path

from ..expression.contracts import digest
from .cn_study import REPORT, verify
from .gtja_audit import audit
from .hs300 import read, write
from .models import TaskSpec
from .registry import Library


def reconcile(r):
    if digest(r["manifest"]) != r["study_id"]:
        raise ValueError("Study metadata mismatch")
    folder = Path(r["artifacts"])
    if read(folder.parent / "fields.json")["audit"] != r["audit_fields"]:
        raise ValueError("Field mismatch")
    with Library(Path(r["db"]), TaskSpec(**r["task"])) as lib:
        for k in r["catalog"]:
            records = {
                e["stage"]: e["metrics"]
                for e in lib.evaluations(k)
                if e["spec"]["experiment"] == r["study_id"]
            }
            if records != {mode: r[mode][k] for mode in ("raw", "joint")}:
                raise ValueError("Evaluation mismatch " + k)


def render(r):
    rows = []
    d = r["dedup"]
    for k, v in r["catalog"].items():
        a, b = r["raw"][k], r["joint"][k]
        z = r["blends"].get(k)
        neighbor = d["nearest_old"].get(k)
        note = "保留"
        if k in d["removed"]:
            note = "并入 " + " / ".join(d["removed"][k])
        elif z and not neighbor:
            note = "证据不足"
        elif any(k in pair for pair in d["review"]):
            note = "收益相关待复核"
        rows.append(
            {
                "id": k,
                "title": escape(v.get("title", "")),
                "formula": escape(v["formula"]),
                "new": bool(z),
                "keep": k in d["keep"],
                "ic": a["rank_ic"],
                "g": a["gross_bp"],
                "t": a["traded"],
                "j": b["gross_bp"],
                "jt": b["traded"],
                "dg": z["gross"] if z else None,
                "dt": z["cost"] / 5 if z else None,
                "neighbor": f"{neighbor['name']} / {neighbor['abs']:.3f}" if neighbor else "—",
                "note": note,
                "years": a["annual"],
            }
        )
    template = Path("design/cn36_view.html").read_text(encoding="utf8")
    return template.replace("__RESULTS__", json.dumps(rows, ensure_ascii=False, allow_nan=False))


def report():
    status = verify()
    r = read(REPORT)
    reconcile(r)
    write(Path("reports/gtja191_audit.json"), audit())
    Path("reports/cn36.html").write_text(render(r), encoding="utf8")
    return status
