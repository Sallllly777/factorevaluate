"""Secondary comparisons. No selection changes permitted after the test."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

guard = install()
import pandas as pd
from fe_memory.base import check, file_hash, read
from market57 import OUT
from report57 import paired


def additional(s):
    folder = OUT / s
    check(file_hash(folder / "daily.csv") == read(folder / "manifest.json")["files"]["daily.csv"])
    d = pd.read_csv(folder / "daily.csv")
    data = {k: x.set_index("signal") for k, x in d.groupby("arm")}
    rows = []
    for a, b in [
        ("Terminal_LM_Trend", "Terminal_R_Trend"),
        ("Terminal_LM_Trend", "Terminal_RM_Trend"),
        ("Terminal_LM", "Terminal_R"),
        ("Mix_LM_Trend", "Mix_R_Trend"),
        ("Mix_LM_Trend", "Mix_RM_Trend"),
        ("Terminal_LM", "First_LM"),
        ("Mix_R_Trend", "BufferTrend"),
        ("Mix_RM_Trend", "BufferTrend"),
        ("Terminal_LM_Trend", "BufferTrend"),
        ("Terminal_R_Trend", "BufferTrend"),
        ("Mix_LM", "Terminal_LM"),
    ]:
        x, y = data[a], data[b]
        z = paired(x, y)
        rows.append(
            dict(
                arm=a,
                control=b,
                **z,
                conversion=(x.conversion_bp - y.conversion_bp).sum(),
                stress_delta=z["delta"] - z["cost"],
                ex_best_day=z["delta"] - (x.net_bp - y.net_bp).max(),
            )
        )
    pd.DataFrame(rows).to_csv(folder / "sensitivity.csv", index=False, float_format="%.10g")
    print(
        s,
        pd.DataFrame(rows)
        .iloc[[0, 1, 6, 7, 8, 9]][
            ["arm", "control", "delta", "low", "high", "wins", "losses", "without_best", "ex_best_day"]
        ]
        .round(2)
        .to_string(index=False),
    )


if __name__ == "__main__":
    for s in ("dev", "test"):
        additional(s)
    check(not guard)
