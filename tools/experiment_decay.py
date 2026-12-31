"""Matched AV decay experiment. Reuse frozen masks, price chain, opening flags and execution code."""

import json
from datetime import datetime
from pathlib import Path

from offline_guard import install

FEES = (0, 2, 3, 5, 10)
WINDOWS = (3, 5, 10)
REGRESSION_FILES = (
    "daily.csv",
    "changes.csv",
    "metrics.csv",
    "blocked.csv",
    "summary.json",
    "comparison.html",
)


def read(path):
    return json.loads(Path(path).read_bytes())


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--regression", required=True, type=Path, help="New output directory of verify_unified.py"
    )
    ap.add_argument(
        "--states", action="store_true", help="Also test published state and volume conditional scores"
    )
    args = ap.parse_args()
    blocked = install()
    import numpy as np
    import pandas as pd
    from cn_diagnostics import daily_rank_ic
    from freeze_module1 import RESULTS, sha, verify

    from factor_evolution.data import store
    from factor_evolution.data.adjustments import adjusted_open_label
    from factor_evolution.evaluation.replay import permissions, prepare_market, replay
    from factor_evolution.evaluation.scores import quintile_target, size_controls
    from factor_evolution.expression.published import postprocess
    from factor_evolution.runner import run

    verify()
    if args.regression.resolve() == RESULTS.resolve():
        raise ValueError("Supply fresh replay results")
    checked = {}
    for item in REGRESSION_FILES:
        checked[item] = sha(args.regression / item)
        if checked[item] != sha(RESULTS / item):
            raise ValueError(f"Five-factor regression changed {item}")
    ref = read(RESULTS / "summary.json")
    path = Path(".local/snapshots") / ref["snapshot"]
    supp = Path(".local/runs/supplements-20261226-194324")
    prefix = "av-state-" if args.states else "av-decay-"
    out = Path(".local/runs") / datetime.now().strftime(prefix + "%Y%m%d-%H%M%S")
    out.mkdir(exist_ok=False)
    print(out, flush=True)
    pool = pd.read_parquet(supp / "members_research.parquet")
    cap = pd.read_parquet(supp / "estimated_float_mv.parquet").float_mv_est_cny.unstack("symbol")
    scores, engine = run(path, ref["formulas"], membership=pool, policy="no_st")
    parent = engine["formulas"]["AV"]
    original, z, _ = size_controls(scores, cap)
    base = scores["AV"].where(original)
    formulas = {"AV": "score"}
    for w in WINDOWS:
        formulas[f"mean{w}"] = f"ts_mean(score,{w})"
        formulas[f"linear{w}"] = f"ts_decay_linear(score,{w})"
    formulas["exp5"] = "ts_decay_exp(score,5,0.8)"
    variants, plans = postprocess(base, parent, formulas)
    exp_reference = sum(base.shift(lag) * 0.8**lag for lag in range(5)) / sum(
        0.8**lag for lag in range(5)
    )
    np.testing.assert_allclose(variants["exp5"], exp_reference, atol=1e-14, rtol=1e-14, equal_nan=True)
    extra = {}
    if args.states:
        from factor_evolution.data.quality import daily_quality, selection
        from factor_evolution.expression.compiler import compile_formula
        from factor_evolution.expression.state import advance_state

        q = daily_quality(pd.read_parquet(path / "bars.parquet"), pool.index, pool.columns)
        active = q.active.unstack("symbol")
        member = pool & ~q.st.unstack("symbol") & (~active | selection(q, "no_st"))
        # The trigger uses unadjusted share volume and includes the signal day.
        vol = store.panels(path, ["volume"], "parquet")["volume"]
        ma = vol.rolling(20, min_periods=20).mean()
        trigger = vol.gt(ma).astype(float).where(ma.notna())
        recipes = {
            "trade": "trade_when(trigger,score,-1)",
            "cap02": "delta_cap(score,0.02)",
            "cap05": "delta_cap(score,0.05)",
            "ema10": "ts_ema(score,10)",
            "fast_high": "where(trigger,ts_decay_linear(score,3),ts_decay_linear(score,10))",
            "slow_high": "where(trigger,ts_decay_linear(score,10),ts_decay_linear(score,3))",
        }
        further, records = postprocess(
            base, parent, recipes, active=active, member=member, trigger=trigger
        )
        variants.update(further)
        plans.update(records)
        # Verify continuation after the last 2023 signal using only inputs known to that day.
        boundary = len(pool.loc[:"2023-12-31"])
        restored = []
        for name, expr in recipes.items():
            plan = compile_formula(expr, {"score": "ratio", "trigger": "flag"})
            if not plan.stateful:
                continue
            inputs = [trigger.where(active & member), base] if name == "trade" else [base]
            identity = parent["cache_key"]
            first, _, point = advance_state(
                plan,
                [x.iloc[:boundary] for x in inputs],
                active.iloc[:boundary],
                member.iloc[:boundary],
                context=identity,
            )
            tail, _, _ = advance_state(
                plan,
                inputs,
                active,
                member,
                context=identity,
                initial=json.loads(json.dumps(point, allow_nan=False)),
            )
            pd.testing.assert_frame_equal(pd.concat([first, tail]), variants[name], check_exact=True)
            restored.append(name)
        # Independent route through the ordinary formula runner, including BRAIN import.
        direct, _ = run(path, read("examples/av_state.json"), membership=pool, policy="no_st")
        for key, value in direct.items():
            pd.testing.assert_frame_equal(value, variants[key], check_exact=True)
        translated, _ = run(
            path,
            read("examples/brain_state.json"),
            membership=pool,
            policy="no_st",
            dialect="brain",
            accept_local=True,
        )
        pd.testing.assert_frame_equal(translated["AV_update"], variants["trade"], check_exact=True)
        extra = {
            "full_parity": [*direct, "brain:AV_update"],
            "state_replay": {"through": str(pool.index[boundary - 1].date()), "exact": restored},
            "trigger": "volume > ts_mean(volume,20), unadjusted shares, strict, including today",
            "recipes": recipes,
            "state_sha256": sha(Path("src/factor_evolution/expression/state.py")),
        }
    for w in WINDOWS:
        expected = sum(base.shift(lag) * (w - lag) for lag in range(w)) / (w * (w + 1) / 2)
        np.testing.assert_allclose(
            variants[f"linear{w}"], expected, atol=1e-14, rtol=1e-14, equal_nan=True
        )
    # Future labels never select holdings or determine dates.
    label = adjusted_open_label(
        store.panels(path, ["open"], "parquet")["open"], store.factor_panel(path)
    )
    mkt = prepare_market(
        pd.read_parquet(path / "bars.parquet"),
        pool.index,
        pool.columns,
        read("contracts/cn_exits_2025.json"),
    )
    permits = permissions(mkt, pd.read_parquet(RESULTS / "verified_limits.parquet"))
    start = max(x["history"] for x in plans.values())
    days = pool.index[start:-2]
    shared = original.copy()
    for v in variants.values():
        shared &= v.notna()

    def paired(x):
        x = x.to_numpy()
        avg = x.mean()
        u = x - avg
        v = u @ u + 2 * sum((1 - j / 6) * (u[j:] @ u[:-j]) for j in range(1, 6))
        radius = 1.96 * np.sqrt(max(v, 0)) / len(u)
        return {"mean": float(avg), "lo": float(avg - radius), "hi": float(avg + radius)}

    def calc(x, mask, first):
        score = x.where(mask)
        ic, n = daily_rank_ic({"s": score.iloc[first:-2]}, label.iloc[first:-2])
        goal = quintile_target(score, mask)
        frame, events, _ = replay(goal, z, mkt, permits, first, exchange=True, cost_bp=5.0)
        if not frame.index.equals(ic.index):
            raise ValueError("Unequal dates")
        frame["ic"] = ic.s
        frame["eligible"] = mask.sum(axis=1)
        avg = frame.mean(numeric_only=True)
        summary = {
            "days": len(frame),
            "mean_stocks": float(avg.eligible),
            "ic_labels": n,
            "rank_ic": float(avg.ic),
            "gross_bp": float(avg.gross_bp),
            "traded": float(avg.traded),
            "cost_bp": float(5 * avg.traded),
            "net_bp": float(avg.net_bp),
            "net_interval": paired(frame.net_bp),
            "after_2022_net_bp": float(frame.net_bp[frame.index.year > 2022].mean()),
            "break_even_bp": float(avg.gross_bp / avg.traded),
            "blocked": int(frame.blocked_sell.sum() + frame.blocked_buy.sum()),
            "abs_size": float(frame.size_z.abs().mean()),
            "fee_scenarios": {str(c): float(avg.gross_bp - c * avg.traded) for c in FEES},
            "year_net_bp": {
                str(k): float(v) for k, v in frame.groupby(frame.index.year).net_bp.mean().items()
            },
            "events": events,
        }
        return frame, summary

    _, full = calc(base, original, parent["history"])
    for key in ("net_bp", "traded", "rank_ic", "gross_bp"):
        np.testing.assert_allclose(
            full[key], ref["stages"]["integrated"]["AV"][key], atol=1e-11, rtol=0
        )
    if args.states:
        # Audit separately: retain previously published conditional scores after a gap
        # while the 20-day share-volume window is warming up again.
        alternate = member & active & variants["trade"].notna()
        _, alternate_metrics = calc(variants["trade"], alternate, start)
        extra["trade_without_parent_filter"] = {
            "additional_stock_days": int((alternate & ~original).loc[days].sum().sum()),
            "metrics": alternate_metrics,
        }
    metrics = {}
    series = {}
    for view in ["own", "shared"]:
        group = {}
        for name, x in variants.items():
            mask = shared if view == "shared" else original & x.notna()
            daily, row = calc(x, mask, start)
            group[name] = row
            series[view, name] = daily
        for name, row in group.items():
            daily = series[view, name]
            control = series[view, "AV"]
            row["net_change"] = paired(daily.net_bp - control.net_bp)
            row["turnover_reduction"] = float(1 - row["traded"] / group["AV"]["traded"])
            row["gross_change_bp"] = float((daily.gross_bp - control.gross_bp).mean())
            row["cost_saved_bp"] = float(5 * (control.traded - daily.traded).mean())
            if args.states:
                row["vs_linear10"] = paired(daily.net_bp - series[view, "linear10"].net_bp)
            if name.startswith(("linear", "exp", "ema")):
                w = plans[name]["history"] - parent["history"] + 1
                row["vs_same_mean"] = paired(daily.net_bp - series[view, f"mean{w}"].net_bp)
        metrics[view] = group
        print(view, {k: round(v["net_bp"], 4) for k, v in group.items()}, flush=True)
    if args.states:
        reference = read("reports/av_decay_v1.json")["metrics"]["own"]
        check_fields = ("rank_ic", "gross_bp", "traded", "cost_bp", "net_bp")
        for key, old in reference.items():
            np.testing.assert_allclose(
                [metrics["own"][key][f] for f in check_fields],
                [old[f] for f in check_fields],
                atol=1e-10,
                rtol=0,
                err_msg=key,
            )
        extra["verified_controls"] = list(reference)
    report = {
        **extra,
        "release": "m1-hs300-v1",
        "snapshot": ref["snapshot"],
        "regression": str(args.regression),
        "matched_sha256": checked,
        "signal_start": str(days[0].date()),
        "signal_end": str(days[-1].date()),
        "parent_full": full,
        "parent": parent,
        "plans": plans,
        "metrics": metrics,
        "experiment_sha256": sha(Path(__file__)),
        "postprocess_sha256": sha(Path("src/factor_evolution/expression/published.py")),
    }
    if set(blocked) - {"subprocess.Popen"}:
        raise RuntimeError("Unexpected audit event")
    pd.concat(series, names=["view", "factor", "signal"]).to_csv(out / "daily.csv")
    pd.DataFrame(
        [
            {
                "view": v,
                "name": k,
                **{a: b for a, b in row.items() if not isinstance(b, (list, dict))},
                **row["year_net_bp"],
                "delta": row["net_change"]["mean"],
                "lower": row["net_change"]["lo"],
                "upper": row["net_change"]["hi"],
            }
            for v, stats in metrics.items()
            for k, row in stats.items()
        ]
    ).to_csv(out / "metrics.csv", index=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
