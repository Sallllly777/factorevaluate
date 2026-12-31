"""Historical illustration only. Add a single old seed to a fixed score at 20%."""

import json
from pathlib import Path

from offline_guard import install


def main():
    install()
    import numpy as np
    import pandas as pd

    from factor_evolution.data import store
    from factor_evolution.evaluation.replay import permissions, prepare_market, replay
    from factor_evolution.evaluation.scores import quintile_target, size_controls
    from factor_evolution.expression.operators.exposure import rank
    from factor_evolution.expression.research import RISK, load_companion
    from factor_evolution.runner import run

    def read(p):
        return json.loads(Path(p).read_bytes())

    ref = read("reports/neutral_v1.json")
    root = Path(".local/snapshots") / ref["snapshot"]
    supp = Path(".local/runs/supplements-20261226-194324")
    pool = pd.read_parquet(supp / "members_research.parquet")
    close = store.panels(root, ["close"], "parquet")["close"]
    cap = pd.read_parquet(supp / "estimated_float_mv.parquet").float_mv_est_cny.unstack("symbol")
    risk, checks = load_companion(Path(ref["companion"]), ref["snapshot"], RISK, close)
    assert checks == ref["files"]
    signals, _ = run(root, ref["formulas"], policy="no_st", membership=pool)
    valid, z, _ = size_controls(signals, cap)
    for x in risk.values():
        valid &= x.notna()
    valid = rank(signals["A"].where(valid), risk["industry"]).notna()
    assert int(valid.iloc[60:-2].values.sum()) == ref["coverage"]["matched"]
    market = prepare_market(
        pd.read_parquet(root / "bars.parquet"),
        pool.index,
        pool.columns,
        read("contracts/cn_exits_2025.json"),
    )
    permits = permissions(
        market, pd.read_parquet(".local/runs/unified-20261226-200755/verified_limits.parquet")
    )
    ranks = {k: x.where(valid).rank(axis=1, pct=True) for k, x in signals.items()}

    def simulate(score):
        target = quintile_target(score, valid)
        return replay(target, z, market, permits, 60, exchange=True, cost_bp=5)[0]

    standalone = {k: simulate(x) for k, x in ranks.items()}
    for k, frame in standalone.items():
        for name in ("net_bp", "traded", "gross_bp"):
            assert abs(float(frame[name].mean()) - ref["metrics"][k]["raw"][name]) < 1e-9
    results = []
    for anchor in ["A", "cap02"]:
        base = standalone[anchor]
        for k, s in ranks.items():
            if k == anchor:
                continue
            blend = simulate(0.8 * ranks[anchor] + 0.2 * s)
            delta = blend.net_bp - base.net_bp
            gross = blend.gross_bp - base.gross_bp
            cost = 5 * (blend.traded - base.traded)
            assert np.allclose(delta, gross - cost)
            u = (delta - delta.mean()).to_numpy()
            rad = (
                1.96
                * np.sqrt(max(0, u @ u + 2 * sum((1 - j / 6) * (u[j:] @ u[:-j]) for j in range(1, 6))))
                / len(u)
            )
            results.append(
                {
                    "anchor": anchor,
                    "leg": k,
                    "base": float(base.net_bp.mean()),
                    "blended": float(blend.net_bp.mean()),
                    "gross_delta": float(gross.mean()),
                    "cost_delta": float(cost.mean()),
                    "net_delta": float(delta.mean()),
                    "ci95": [float(delta.mean() - rad), float(delta.mean() + rad)],
                    "annual_delta": {
                        str(y): float(v) for y, v in delta.groupby(delta.index.year).mean().items()
                    },
                    "linear_proxy_delta": float(0.2 * (standalone[k].net_bp - base.net_bp).mean()),
                }
            )
    print(
        json.dumps(
            {"source": "reports/neutral_v1.json", "days": len(base), "weight": 0.2, "results": results},
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
