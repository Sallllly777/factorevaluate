"""Render the verified offline report without browser dependencies."""

import json
from pathlib import Path

from offline_guard import install


def main():
    install()
    from factor_evolution.library.batch3 import REPORT, fetch

    fetch("verify")
    data = json.loads(REPORT.read_bytes())
    import pandas as pd

    from factor_evolution.evaluation.incremental import Account, compare
    from factor_evolution.library.study import FOLDS

    root = Path(data["artifacts"])
    race = json.loads((root / "race.json").read_bytes())

    def account(p):
        daily = pd.concat(
            [pd.read_parquet(root / "race" / k / p / "selected/daily.parquet") for k, _, _ in FOLDS]
        )
        return Account(daily, None, [], [], data["study_id"])

    extra = compare(account("S0"), account("S4"))
    extra["study_id"] = data["study_id"]
    extra["random_matches"] = [
        int(s)
        for s, picks in race["random_picks"].items()
        if picks == [race["arms"][k]["S4"]["winner"] for k, _, _ in FOLDS]
    ]
    extra["vs_cap02"] = {}
    for key, row in data["comparison"].items():
        selected, base = row["all"]["selected"], row["all"]["baseline"]
        extra["vs_cap02"][key] = {
            str(f): selected["gross_bp"] - base["gross_bp"] - f * (selected["traded"] - base["traded"])
            for f in (0, 5, 10)
        }
    Path("reports/m3_s4_vs_s0.json").write_text(
        json.dumps(extra, allow_nan=False, indent=2), encoding="utf8"
    )
    data["direct"] = extra
    slim = {
        k: data[k]
        for k in ("study_id", "direct", "experiments", "comparison", "decisions", "arms", "random")
    }
    payload = json.dumps(slim, allow_nan=False).replace("<", r"\u003c")
    page = Path("design/batch3_report.html").read_text(encoding="utf8")
    REPORT.with_suffix(".html").write_text(page.replace("__RECORD__", payload), encoding="utf8")


if __name__ == "__main__":
    main()
