"""Freeze a shadow challenger and show its executed P&L separately from the main search."""

import json
from pathlib import Path

from offline_guard import install


def main():
    install()
    import numpy as np
    import pandas as pd

    from factor_evolution.expression.contracts import digest
    from factor_evolution.expression.research import file_hash
    from factor_evolution.library.evolution import gate
    from factor_evolution.library.hs300 import read, write
    from factor_evolution.library.records import stamp, utc
    from factor_evolution.search.experiment import seal

    root = Path("reports")
    r = read(root / "fourth_v1.json")
    a = read(root / "fourth_attribution.json")
    check = read(root / "fourth_verification.json")
    if (
        a["identity"] != r["identity"]
        or check["identity"] != r["identity"]
        or a["daily"] != file_hash(root / "fourth_attribution.csv")
        or a["code"] != file_hash(Path("tools/fourth_attribution.py"))
        or any(file_hash(root / name) != sha for name, sha in r["files"].items())
    ):
        raise ValueError("Unverified inputs")
    rows = pd.read_csv(root / "fourth_attribution.csv", index_col=0)
    baseline = pd.read_csv(root / "fourth_daily.csv", index_col=0)
    if not rows.index.equals(baseline.index):
        raise ValueError("Calendar")
    plan = {
        "study": r["study"],
        "control": "prior",
        "cost_bp": 5,
        "stress_bp": 10,
        "selected": "adaptive",
        "formula": r["spec"]["config"]["anchor"],
        "overlay": a["code"],
        "limit_source": "pretest_train_mean",
        "criterion": "positive net, positive paired lower bound vs prior after charges, feasibility and risk",
        "max_drawdown_bp": r["totals"]["metrics"]["prior"]["drawdown_bp"] * 1.2,
        "max_exposure": 1.0,
        "exposure_definition": "maximum target scale",
        "data_requirement": "new forward period after freeze only",
    }
    path = root / ("fourth_plan_" + digest(plan)[:16] + ".json")
    plan["frozen"] = read(path)["frozen"] if path.exists() else stamp(utc())
    seal(path, plan)
    summary = {
        "plan": plan,
        "status": gate(plan, None),
        "plan_id": digest(plan),
        "verified": check,
        "source": file_hash(root / "fourth_attribution.json"),
    }
    days = rows.index.tolist()
    series = {}
    for k in ("adaptive", "prior", "full", "prior_cost"):
        x = rows[[k + "_gross_bp", k + "_traded"]].to_numpy()
        pnl = x[:, 0] - 5 * x[:, 1]
        if not np.isclose(pnl.mean(), a["metrics"][k]["net_bp"], atol=1e-9, rtol=0):
            raise ValueError("P&L drift")
        series[k] = x.tolist()
    summary.update(
        cumulative_bp=a["metrics"]["adaptive"]["net_bp"] * len(days),
        break_even_bp=a["metrics"]["adaptive"]["gross_bp"] / a["metrics"]["adaptive"]["traded"],
    )
    write(root / "fourth_challenger.json", summary)
    payload = {"series": series, "dates": days, "fold": baseline.fold.tolist()}
    template = Path("design/fourth_candidate.html").read_text(encoding="utf8")
    (root / "fourth_candidate.html").write_text(
        template.replace("__DATA__", json.dumps(payload, allow_nan=False)), encoding="utf8"
    )
    print(path, summary["status"], summary["cumulative_bp"], summary["break_even_bp"])


if __name__ == "__main__":
    main()
