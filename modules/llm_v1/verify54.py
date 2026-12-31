"""Offline accounting and post-hoc rule equivalence. No network calls."""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src", "modules/memory_v1/src")]
from offline_guard import install

if __name__ == "__main__":
    denied = install()
import numpy as np
import pandas as pd
from evaluate54 import design
from fe_memory.base import check, digest, read, seal
from live54 import receipts
from menu54 import answer
from parents54 import OLD, OUT, ROOT
from selection53 import pick, slate, source


def verify():
    exp, jobs = design()
    folds, _ = source()
    ledger, fees = receipts()
    locked = read(ROOT / "selection.json")
    stats = read(OUT / "report.json")
    log = locked["log"]
    check(stats["api"] == fees == locked["cost"] and stats["selection"] == digest(log))
    daily = pd.read_csv(OUT / "daily.csv")
    checks = {}
    for k, x in daily.groupby("arm"):
        check(x.signal.nunique() == len(x) == 479 and x.signal.is_monotonic_increasing)
        m = stats["metrics"][k]
        for c, b in [("net_bp", 5), ("stress_net_bp", 10)]:
            check(np.allclose(x[c], x.gross_bp - b * (x.buy + x.sell), atol=1e-9, rtol=0))
        check(abs(x.net_bp.sum() - m["cumulative_bp"]) < 1e-7)
        if m["same"]:
            y = daily[daily.arm == m["same"]]
            check(x.iloc[:, 1:].reset_index(drop=True).equals(y.iloc[:, 1:].reset_index(drop=True)))
    check(len(stats["metrics"]) == daily.arm.nunique() == 28)
    traces = pd.read_csv(OUT / "weights.csv")
    decisions = pd.read_csv(OUT / "decisions.csv")
    check(len(decisions) == 24 * 21)
    for t, f in folds.items():
        check(read(ROOT / "log" / (t + ".json")) == log[t])
        prior = read(OLD / "audit" / (t + ".json"))
        rank = exp["ranks"][t]
        check(
            rank["stop"] == f["search"]
            and f["search"] + 1 < f["review"][0][0]
            and f["cut"] + 1 < f["first"]
        )
        p = jobs[t + ".New"]
        q = jobs[t + ".Fix"]
        check(dict(q, defect=[]) == p and q["defect"] == rank["stats"][rank["new"]]["defect"])
        # Observed after responses. Test a literal, independently constructed alternative.
        tree = dict(
            op="safe_div",
            version=1,
            args=[
                exp["seeds"][rank["new"]]["tree"],
                dict(op="ts_std", version=1, args=[dict(field="returns", recipe_version=1), 20]),
            ],
        )
        x = log[t]["Fix"]
        check(x["node"]["tree"] == tree)
        checks[t] = dict(seed=rank["new"], tree_digest=digest(tree), plan=x["id"], choice=x["choice"])
        for arm, r in log[t].items():
            if arm != "Rule":
                k = t + "." + arm
                response = ledger[k]["decision"]["id"]
                check(answer(jobs[k]["options"][response - 1]) == r["edit"])
            else:
                check(r["edit"] == dict(node="N0", expr=["ts_decay_linear", "X", 5]))
            new = slate(prior + ([r] if r["novel"] else []))
            check([z["id"] for z in new] == r["slate"] and pick(new) == r["choice"])
        for arm, z in traces[traces.period == t].groupby("arm"):
            n = np.arange(len(z))
            check(np.array_equal(z.settled, np.maximum(0, n - 1)))
            check(len(z) == f["stop"] - f["first"])
            check(
                set(z.weight) <= {0, 0.25, 0.5, 1}
                and (z.loc[z.weight.eq(0).cummax(), "weight"] == 0).all()
            )
            check(np.allclose(z.net_seen / np.sqrt(z.settled.clip(lower=1)) / z.sigma, z.z))
            check(
                abs(
                    decisions[(decisions.period == t) & (decisions.arm == arm + "_Dyn")].weight.item()
                    - z.weight.mean()
                )
                < 1e-12
            )
    seal(
        OUT / "equivalent_rule.json",
        dict(posthoc=True, rule="safe_div(seed,ts_std(returns,20))", exact_trees=checks),
    )
    print(
        "OK: 72 receipts, 96 proposals, 24 exact rule trees, 504 decisions,", len(daily), "ledger days"
    )


if __name__ == "__main__":
    verify()
    check(not denied)
