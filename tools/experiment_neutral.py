"""Five published alphas and capped AV. Compare score residuals on an identical universe."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from offline_guard import install


def read(p):
    return json.loads(Path(p).read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("research", type=Path)
    args = ap.parse_args()
    install()
    import numpy as np
    import pandas as pd
    from cn_diagnostics import daily_rank_ic
    from freeze_module1 import RESULTS, verify

    from factor_evolution.data import store
    from factor_evolution.data.adjustments import adjusted_open_label
    from factor_evolution.evaluation.replay import permissions, prepare_market, replay
    from factor_evolution.evaluation.scores import quintile_target, size_controls
    from factor_evolution.expression.compiler import compile_formula
    from factor_evolution.expression.engine import evaluate
    from factor_evolution.expression.research import RISK, file_hash, load_companion
    from factor_evolution.runner import run

    verify()
    base = read(RESULTS / "summary.json")
    sid = base["snapshot"]
    root = Path(".local/snapshots") / sid
    supp = Path(".local/runs/supplements-20261226-194324")
    out = Path(".local/runs") / datetime.now().strftime("neutral-%Y%m%d-%H%M%S")
    out.mkdir(exist_ok=False)
    print(out, flush=True)
    pool = pd.read_parquet(supp / "members_research.parquet")
    cap = pd.read_parquet(supp / "estimated_float_mv.parquet").float_mv_est_cny.unstack("symbol")
    inputs = store.panels(root, ["close", "open"], "parquet")
    risk, hashes = load_companion(args.research, sid, RISK, inputs["close"])
    formulas = {**base["formulas"], "cap02": read("examples/av_state.json")["cap02"]}
    signals, engine = run(root, formulas, policy="no_st", membership=pool)
    eligible, z, _ = size_controls({k: signals[k] for k in base["formulas"]}, cap)
    if (eligible & signals["cap02"].isna()).any().any():
        raise ValueError("Unexpected cap gaps")
    complete = eligible.copy()
    for key, x in risk.items():
        complete &= x.notna() if key == "industry" else np.isfinite(x)
    ind = risk["industry"]
    # Count actual complete cases per date and group before forming any portfolios.
    from factor_evolution.expression.operators.exposure import rank

    valid = rank(signals["A"].where(complete), ind).notna()
    order = ("log_size", "beta60", "vol20", "log_amount20")
    stage = {
        "raw": "s",
        "size": "cs_resid(s,log_size)",
        "industry": "group_neutralize(s,industry)",
        "styles": "cs_style_neut(s,log_size,beta60,vol20,log_amount20)",
        "joint": "cs_regression_neut(s,industry,log_size,beta60,vol20,log_amount20)",
    }
    plans = {k: compile_formula(v, {"s": "ratio", **RISK}) for k, v in stage.items()}
    label = adjusted_open_label(inputs["open"], store.factor_panel(root))
    market = prepare_market(
        pd.read_parquet(root / "bars.parquet"),
        pool.index,
        pool.columns,
        read("contracts/cn_exits_2025.json"),
    )
    permits = permissions(market, pd.read_parquet(RESULTS / "verified_limits.parquet"))
    start = 60
    days = pool.index[start:-2]
    windows = {"unrestricted": eligible, "complete": complete, "matched": valid}
    if valid.loc[days].sum(axis=1).min() < 100:
        raise ValueError("Insufficient sample")
    summary = {
        "snapshot": sid,
        "companion": str(args.research),
        "files": hashes,
        "stages": stage,
        "script": file_hash(__file__),
        "build": engine["build"],
        "days": len(days),
        "first": str(days[0].date()),
        "last": str(days[-1].date()),
        "coverage": {k: int(v.loc[days].sum().sum()) for k, v in windows.items()},
        "formulas": formulas,
        "metrics": {},
    }

    def hac(x):
        a = x.to_numpy()
        u = a - a.mean()
        rad = (
            1.96
            * np.sqrt(max(0, u @ u + 2 * sum((1 - i / 6) * (u[i:] @ u[:-i]) for i in range(1, 6))))
            / len(u)
        )
        return [float(a.mean() - rad), float(a.mean() + rad)]

    def measure(x, m, first):
        s = x.where(m)
        ic, _ = daily_rank_ic({"s": s.iloc[first:-2]}, label.iloc[first:-2])
        goal = quintile_target(s, m)
        frame, _, _ = replay(goal, z, market, permits, first, exchange=True, cost_bp=5.0)
        if not frame.index.equals(ic.index):
            raise ValueError("Misaligned IC")
        frame["ic"] = ic.s
        frame["eligible"] = m.sum(axis=1)
        frame["target_beta"] = (goal * risk["beta60"]).sum(axis=1)
        return frame

    # Reproduce both frozen reference dates before changing the warm-up.
    for key, x in signals.items():
        if key == "cap02":
            ref = read("reports/av_state_v1.json")["metrics"]["own"][key]
        else:
            ref = base["stages"]["integrated"][key]
        before = measure(x, eligible, len(pool) - 2 - ref.get("days", base["days"]))
        for col in ["net_bp", "traded", "gross_bp", "ic"]:
            np.testing.assert_allclose(
                before[col].mean(), ref["rank_ic" if col == "ic" else col], rtol=0, atol=1e-10
            )
    print("Six controls reproduced", flush=True)
    daily = {}
    for key, x in signals.items():
        adjusted = evaluate(
            plans, {"s": x, **risk}, active=inputs["close"].notna(), eligible=valid
        ).signals
        for name, v in adjusted.items():
            if not v.notna().equals(valid):
                raise ValueError(f"Sample changed for {key} {name}")
        residual = adjusted["joint"]
        # Verify orthogonality before the rank-to-portfolio transform.
        dots = [float(residual.corrwith(risk[k].where(valid), axis=1).abs().max()) for k in order]
        vals = residual.stack()
        means = vals.groupby([vals.index.get_level_values(0), ind.where(valid).stack()]).mean()
        if max(dots + [float(means.abs().max())]) > 1e-8:
            raise ValueError("Residual exposure")
        result = {}
        reference = measure(adjusted["raw"], valid, start)
        for name, v in {"unrestricted": x, "complete": x, **adjusted}.items():
            mask = windows.get(name, valid)
            frame = reference if name == "raw" else measure(v, mask, start)
            daily[key, name] = frame
            delta = frame.net_bp - reference.net_bp
            result[name] = {
                "rank_ic": float(frame.ic.mean()),
                "mean_stocks": float(frame.eligible.mean()),
                "gross_bp": float(frame.gross_bp.mean()),
                "traded": float(frame.traded.mean()),
                "cost_bp": float(frame.traded.mean() * 5),
                "net_bp": float(frame.net_bp.mean()),
                "abs_size": float(frame.size_z.abs().mean()),
                "abs_target_beta": float(frame.target_beta.abs().mean()),
                "blocked": int(frame.blocked_sell.sum() + frame.blocked_buy.sum()),
                "year_net_bp": {
                    str(y): float(m) for y, m in frame.net_bp.groupby(frame.index.year).mean().items()
                },
                "change": float(delta.mean()),
                "change_ci": hac(delta),
                "net_ci": hac(frame.net_bp),
                "net_10bp": float((frame.net_bp - 5 * frame.traded).mean()),
            }
        result["joint"]["max_style_corr"] = max(dots)
        result["joint"]["max_industry_mean"] = float(means.abs().max())
        summary["metrics"][key] = result
        print(key, {n: round(r["net_bp"], 4) for n, r in result.items()}, flush=True)
    pd.concat(daily, names=["factor", "stage", "date"]).to_csv(out / "daily.csv")
    pd.DataFrame(
        [
            {
                "factor": key,
                "stage": name,
                **{k: v for k, v in r.items() if isinstance(v, (float, int))},
                **r["year_net_bp"],
            }
            for key, d in summary["metrics"].items()
            for name, r in d.items()
        ]
    ).to_csv(out / "metrics.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
