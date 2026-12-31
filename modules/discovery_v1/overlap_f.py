"""Additional out-of-universe stress: drop future entrants from their first known entry onward."""

from pathlib import Path

import pandas as pd
from inputs_e import read
from learn_f import D, E
from sensitivity_f import write
from study_f import drawdown, select, transfer


def run():
    logs = read(D / "research.json")
    picks, _, trials = select(logs)
    clock = pd.read_csv(E / "old_signals.csv").set_index("signal")
    entries = {}
    for folder in (
        ".local/bao-2022/supplement/members",
        ".local/llm_v1/holdout26/members",
        ".local/recovery_v1/csi500/members",
    ):
        for f in Path(folder).glob("*.csv"):
            snap = pd.read_csv(f)
            day = max(f.stem, snap.updateDate.max())
            for code in snap.code:
                k = code[3:] + (".XSHG" if code.startswith("sh") else ".XSHE")
                entries[k] = min(day, entries.get(k, "2099-01-01"))

    def exclude(days, names):
        cutoff = pd.to_datetime([entries.get(k, "2099-01-01") for k in names])
        dead = days.values[:, None] >= cutoff.values[None, :]
        print("excluded", dead[days.get_loc("2025-06-06")].sum(), dead[-1].sum())
        return dead

    df = transfer(picks, clock, trials, exclude)
    out = []
    for arm, v in df.groupby("arm"):
        u = df[df.arm == "anchor" + arm[-2:]]
        out.append(
            dict(
                arm=arm,
                net=v.net_bp.sum(),
                dd=drawdown(v.net_bp),
                delta=v.net_bp.sum() - u.net_bp.sum(),
                stale=v.stale.max(),
            )
        )
    x = pd.DataFrame(out)
    print(x.round(2).to_string(index=False))
    write("exclusion", x)
    write("exclusion_daily", df)
