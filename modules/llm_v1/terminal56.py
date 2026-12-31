"""Post-run concentration and within-period comparisons. Never ingested by search."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    guard = install()
import pandas as pd
from bank56 import OUT
from fe_memory.audit import paired
from fe_memory.base import check, seal
from study55 import source55


def main():
    folds, _, _ = source55()
    data = pd.read_csv(OUT / "daily.csv")
    x = {k: z.set_index("signal") for k, z in data.groupby("arm")}
    actions = pd.read_csv(OUT / "actions.csv")
    result = {}
    lines = []
    for right, left in [
        ("Terminal_LM", k)
        for k in ("Buffer", "BufferTrend", "Terminal_R", "Terminal_RM", "Terminal_L", "Second_LM", "LM")
    ] + [("Terminal_R", "Buffer"), ("Terminal_L", "Buffer"), ("Terminal_RM", "Buffer")]:
        a, b = x[left], x[right]
        diff = b.net_bp - a.net_bp
        target = right + " minus " + left
        values = {}
        v = 0
        for t, f in folds.items():
            # Gaps between folds are intentionally absent from the daily ledger.
            u, v = v, v + (f["stop"] - f["first"])
            check((a.fold.iloc[u:v] == f["fold"]).all() and v - u > 0)
            values[t] = float(diff.iloc[u:v].sum())
            if left == "Buffer":
                z = actions[(actions.arm == right.split("_")[1]) & (actions.period == t)].iloc[-1]
                lines.append(
                    dict(
                        arm=right,
                        period=t,
                        plan=z.plan,
                        reason=z.reject,
                        train_bp_day=z.edge,
                        delta_bp=values[t],
                    )
                )
        check(v == len(diff) and abs(sum(values.values()) - diff.sum()) < 1e-6)
        sort = sorted(values.values(), reverse=True)
        result[target] = dict(
            paired=paired(a, b),
            net=float(diff.sum()),
            gross=float((b.gross_bp - a.gross_bp).sum()),
            cost_change=float((b.traded - a.traded).sum() * 5),
            wins=sum(v > 1e-8 for v in values.values()),
            losses=sum(v < -1e-8 for v in values.values()),
            best=max(values, key=values.get),
            best_bp=sort[0],
            without_best=float(sum(sort[1:])),
            without_top3=float(sum(sort[3:])),
            by_fold={g: float(z.sum()) for g, z in diff.groupby(a.fold)},
        )
        r = result[target]
        print(
            target,
            *[
                round(r[k], 2)
                for k in (
                    "net",
                    "gross",
                    "cost_change",
                    "wins",
                    "losses",
                    "best_bp",
                    "without_best",
                    "without_top3",
                )
            ],
            r["best"],
            r["paired"]["ci95"],
        )
    seal(OUT / "terminal.json", result)
    table = pd.DataFrame(lines)
    table.to_csv(OUT / "terminal.csv", index=False)
    print(table[table.arm == "Terminal_LM"].nlargest(4, "delta_bp").to_string(index=False))


if __name__ == "__main__":
    main()
    check(not guard)
