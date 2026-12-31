"""Attribute paired changes after decisions. Never feed these labels back to the policies."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    denied = install()
import pandas as pd
from fe_memory.base import check, read, seal
from parents54 import OUT


def main():
    stats = read(OUT / "report.json")["metrics"]
    edits = pd.read_csv(OUT / "edits.csv")
    decisions = pd.read_csv(OUT / "decisions.csv")
    splits = {}
    for seat, rows in edits[edits.arm == "Fix"].groupby("seed"):
        splits[seat] = dict(
            periods=len(rows),
            beat_parent=int((rows.vs_parent > 0).sum()),
            beat_base=int((rows.vs_base > 0).sum()),
            vs_parent=float(rows.vs_parent.sum()),
            vs_base=float(rows.vs_base.sum()),
        )
    change = {}
    for key in ("PoolKeep", "R1", "R2a"):
        a, b, c = [stats[key + suffix] for suffix in ("", "_25", "_Dyn")]
        sub = decisions[decisions.arm == key].set_index("period")
        dyn = decisions[decisions.arm == key + "_Dyn"].set_index("period")
        check(sub.plan.fillna("").equals(dyn.plan.fillna("")))
        bad = sub.plan.notna() & (sub.diff_bp < -1e-8)
        good = sub.plan.notna() & (sub.diff_bp > 1e-8)

        def effect(q, dynamic=dyn, original=sub):
            return float((dynamic.diff_bp - original.diff_bp)[q].sum())

        total = c["cumulative_bp"] - a["cumulative_bp"]
        change[key] = dict(
            total=total,
            original_losses=effect(bad),
            original_winners=effect(good),
            other=effect(~(bad | good)),
            shrink=b["cumulative_bp"] - a["cumulative_bp"],
            adapt=c["cumulative_bp"] - b["cumulative_bp"],
            gross=479 * (c["gross_bp"] - a["gross_bp"]),
            fees_saved=479 * 5 * (a["traded"] - c["traded"]),
        )
        check(abs(total - change[key]["gross"] - change[key]["fees_saved"]) < 1e-7)
        check(abs(total - effect(bad) - effect(good) - effect(~(bad | good))) < 1e-7)
    out = dict(by_seed_independent_bp=splits, dynamic_minus_full_continuous_bp=change)
    seal(OUT / "attribution.json", out)
    print(out)


if __name__ == "__main__":
    main()
    check(not denied)
