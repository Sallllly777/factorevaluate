"""Offline import audit, five-factor parity and sampled real-data evaluation."""

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from offline_guard import install


def main():
    denied = install()
    import numpy as np
    import pandas as pd
    from freeze_module1 import LOCK, read, sha, verify

    from factor_evolution.data import store
    from factor_evolution.data.quality import daily_quality, selection
    from factor_evolution.expression.compiler import compile_formula
    from factor_evolution.expression.derived import catalog, expand, materialize
    from factor_evolution.expression.dialects.brain import VERSION, translate
    from factor_evolution.expression.dynamic import dynamic_evaluate, signal_window
    from factor_evolution.expression.engine import evaluate
    from factor_evolution.expression.state import subplan
    from factor_evolution.runner import run

    verify()
    out = Path(".local/runs") / datetime.now().strftime("brain-local-%Y%m%d-%H%M%S")
    out.mkdir(exist_ok=False)
    print(out, flush=True)
    baseline = read(LOCK)
    root = Path(".local/snapshots") / baseline["snapshot"]
    meta = store.manifest(root)
    fields = catalog(meta, True)
    pool = pd.read_parquet(".local/runs/supplements-20261226-194324/members_research.parquet")
    base, _ = run(root, baseline["formulas"], membership=pool, policy="no_st")
    local, report = run(
        root,
        read(Path("examples/brain_five.json")),
        membership=pool,
        policy="no_st",
        dialect="brain",
        accept_local=True,
    )
    for k, x in base.items():
        pd.testing.assert_frame_equal(x, local[k], check_exact=True)
    bars = pd.read_parquet(root / "bars.parquet")
    factors = store.factor_panel(root)
    quality = daily_quality(bars, pool.index, pool.columns)
    mask = selection(quality, "no_st") & pool
    member = pool & ~quality.st.unstack("symbol") & (mask | ~quality.active.unstack("symbol"))
    # Compare to an independent reference from the exchange reference close on active pairs.
    prices = store.panels(root, ["close", "preclose"], "parquet")
    ref = (prices["close"] / prices["preclose"] - 1).where(prices["close"].shift().notna() & mask)
    np.testing.assert_allclose(local["return_1d"], ref, equal_nan=True, atol=1e-12, rtol=0)
    print("Daily match", list(base), report["derived"], flush=True)
    source = Path("../../worldquant-brain/mining")

    def load(name):
        with (source / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    library = load("library.csv")
    groups = {
        "history": {
            f"h{i:03d}": s
            for i, s in enumerate(sorted({row["expression"] for row in load("history.csv")}))
        }
    }
    for family in ["Alpha101", "Alpha158"]:
        groups[family] = {row["code"]: row["expression"] for row in library if row["source"] == family}
    anchors = [pool.loc[: f"{y}-12-31"].index[-1] for y in [2023, 2024, 2025]]
    summary = {
        "release": baseline["release"],
        "snapshot": meta["id"],
        "version": VERSION,
        "anchors": [str(d.date()) for d in anchors],
        "inputs": {p: sha(source / p) for p in ("history.csv", "library.csv")},
        "eligible": {str(d.date()): int(mask.loc[d].sum()) for d in anchors},
        "exact_parity": list(base),
        "sessions": len(pool),
        "derived": report["derived"],
        "groups": {},
    }
    reviews = {}
    for family, formulas in groups.items():
        items = {k: translate(s, fields) for k, s in formulas.items()}
        reviews[family] = items
        plans = {k: compile_formula(v["tree"], fields) for k, v in items.items() if "tree" in v}
        names, recipes = expand(plans, fields)
        raw, _ = materialize(store.panels(root, names, "parquet"), factors, recipes)
        valid = Counter()
        # A stateful signal must consume the complete sequence of published parents.
        for k in [k for k, p in plans.items() if p.stateful]:
            plan = plans.pop(k)
            x = dynamic_evaluate({k: plan}, raw, factors, eligible=mask, member=member).signals[k]
            for anchor in anchors:
                n = int(x.loc[anchor].notna().sum())
                items[k].setdefault("checked", {})[str(anchor.date())] = n
                valid[k] += int(n > 0)
        for anchor in anchors:
            # Test against the available past only. Do not use a globally normalized price path.
            for start in range(0, len(plans), 12):
                keys = list(plans)[start : start + 12]
                subset = {k: plans[k] for k in keys}
                window = signal_window(
                    raw, factors, anchor, max(p.root.history for p in subset.values())
                )
                active = window["close"].notna()
                batch = evaluate(
                    subset, window, active=active, eligible=mask.loc[active.index], calendar=pool.index
                )
                for key, score in batch.signals.items():
                    n = int(score.iloc[-1].notna().sum())
                    items[key].setdefault("checked", {})[str(anchor.date())] = n
                    valid[key] += int(n > 0)
                    if n == 0:
                        # Diagnose strict windows without loosening their missing-data rules.
                        child_plans = {
                            f"{i}-{node.op.name}": subplan(subset[key], node)
                            for i, node in enumerate(subset[key].order)
                            if node.op
                        }
                        if child_plans:
                            values = evaluate(
                                child_plans,
                                window,
                                active=active,
                                eligible=mask.loc[active.index],
                                calendar=pool.index,
                            )
                            items[key].setdefault("empty_trace", {})[str(anchor.date())] = {
                                label: int(x.iloc[-1].notna().sum())
                                for label, x in values.signals.items()
                            }
        summary["groups"][family] = {
            "total": len(formulas),
            "status": dict(Counter(v["status"] for v in items.values())),
            "compiled": len(valid),
            "coverage_80pct_each_date": sum(
                all(items[key]["checked"][d] >= 0.8 * size for d, size in summary["eligible"].items())
                for key in valid
            ),
            "nonempty_each_date": sum(n == len(anchors) for n in valid.values()),
            "empty_any": [k for k in valid if valid[k] < len(anchors)],
        }
        print(family, summary["groups"][family], flush=True)
    if set(denied) - {"subprocess.Popen"}:
        raise RuntimeError("Unexpected offline operation")
    (out / "reviews.json").write_text(
        json.dumps(reviews, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
