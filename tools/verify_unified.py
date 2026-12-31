"""Reproduce archived HS300 diagnostics, then ablate changes on an identical calendar."""

import argparse
import itertools
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from offline_guard import install


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rq", type=Path, default=Path(".local/runs/rq-20261226-195914"))
    parser.add_argument(
        "--supplements", type=Path, default=Path(".local/runs/supplements-20261226-194324")
    )
    parser.add_argument(
        "--members", type=Path, default=Path(".local/runs/hs300-20261225-204332/members.parquet")
    )
    args = parser.parse_args()
    blocked = install()
    import numpy as np
    import pandas as pd
    from cn_diagnostics import daily_rank_ic, diagnostic

    from factor_evolution.data import store
    from factor_evolution.data.adjustments import adjusted_open_label
    from factor_evolution.data.exits import check_exits
    from factor_evolution.data.hs300 import reconcile_membership
    from factor_evolution.data.limits import screen_limits
    from factor_evolution.data.vendor_limits import combine_limits
    from factor_evolution.evaluation.replay import permissions, prepare_market, replay
    from factor_evolution.evaluation.scores import quintile_target, size_controls
    from factor_evolution.runner import run

    output = Path(".local/runs") / datetime.now().strftime("unified-%Y%m%d-%H%M%S")
    output.mkdir(exist_ok=False)
    print(output, flush=True)
    prior = read("reports/hs300_coverage.json")
    src = args.supplements
    supp = read(src / "summary.json")
    rq = read(args.rq / "summary.json")
    csv = args.rq / "limits.csv"
    require(digest(csv) == rq["csv_sha256"], "Invalid vendor file checksum")
    snap = Path(".local/snapshots") / prior["union"]["snapshot"]
    meta = store.manifest(snap)
    require(meta["id"] == supp["snapshot"] and not supp["partial_turn"], "Wrong supplementary run")
    bars = pd.read_parquet(snap / "bars.parquet")
    original = pd.read_parquet(args.members)
    require(sha256(original.to_numpy().tobytes()).hexdigest() == meta["membership_hash"], "Mask hash")
    members = pd.read_parquet(src / "members_research.parquet")
    calendar, symbols = members.index, members.columns
    check, _ = reconcile_membership(original, read("contracts/hs300_events.json")["events"])
    pd.testing.assert_frame_equal(check, members, check_exact=True)
    require(
        len(calendar) == 969 and len(symbols) == 426 and members.sum(axis=1).eq(300).all(),
        "Wrong sample",
    )
    exits = read("contracts/cn_exits_2025.json")
    _, missing = check_exits(bars, exits, calendar[-1])
    require(not missing, "Unexpected early exits")
    cap = pd.read_parquet(src / "estimated_float_mv.parquet")
    require(cap.index.equals(bars.index), "Unaligned cap table")
    np.testing.assert_allclose(
        cap.float_mv_est_cny,
        bars.close * bars.volume * 100 / cap.turn_pct.where(cap.active),
        rtol=1e-12,
        equal_nan=True,
    )
    cap = cap.float_mv_est_cny.unstack("symbol")
    rules = pd.read_parquet(src / "opening.parquet")
    ipo = pd.read_csv(src / "securities.csv", index_col="symbol", parse_dates=["ipoDate"]).ipoDate
    pd.testing.assert_frame_equal(rules, screen_limits(bars, calendar, ipo), check_exact=True)
    quotes = pd.read_csv(csv, parse_dates=["date"]).set_index(["symbol", "date"]).sort_index()
    for alias in read("contracts/symbol_history.json"):
        old = quotes.loc[alias["previous"]]
        new = quotes.loc[alias["canonical"]]
        pd.testing.assert_frame_equal(old, new[new.index < pd.Timestamp(alias["effective"])])
    band = combine_limits(bars, rules, quotes)
    band.to_parquet(output / "verified_limits.parquet")
    mask = members.T.stack().reindex(bars.index)

    def counts(part):
        return {
            "rows": len(part),
            "source": part.source.value_counts().to_dict(),
            "missing_vendor": int((~part.vendor_present).sum()),
            "matched_active": int((part.quote_match & ~part.suspended).sum()),
            "at_upper": int(part.at_upper.sum()),
            "at_lower": int(part.at_lower.sum()),
            "unknown": int(part.unknown.sum()),
        }

    limits = {
        "all": counts(band),
        "members": counts(band[mask]),
        "supplemented": rules.reason[band.source.eq("supplement")].value_counts().to_dict(),
    }
    print("Limits", limits, flush=True)
    require(not band.source.eq("conflict").any(), "Inspect conflicting prices before proceeding")
    formulas = read("reports/cn_daily_validation.json")["formulas"]
    label = adjusted_open_label(
        store.panels(snap, ["open"], "parquet")["open"], store.factor_panel(snap)
    )
    report = {
        "snapshot": meta["id"],
        "dates": meta["session_range"],
        "rows": len(bars),
        "sessions": len(calendar),
        "symbols": len(symbols),
        "formulas": formulas,
        "one_way_bp": 5.0,
        "rqalpha": rq,
        "limits": limits,
        "membership_changes": int((original != members).any(axis=1).sum()),
        "input_hashes": {
            str(p): digest(p)
            for p in [
                args.members,
                src / "members_research.parquet",
                src / "opening.parquet",
                src / "estimated_float_mv.parquet",
                Path("contracts/cn_exits_2025.json"),
                Path("contracts/hs300_events.json"),
                Path("contracts/symbol_history.json"),
            ]
        },
        "stages": {},
        "records": {},
        "years": {},
    }
    details, attempts = {}, []
    for phase, pool, ref in [
        ("before", original, prior["provider_proxy_no_st"]),
        ("members", members, supp["unconstrained_research_diagnostic"]),
    ]:
        scores, plans = run(snap, formulas, membership=pool, policy="no_st")
        stats, legacy = diagnostic(scores, label)
        require(stats["ic_days"] == ref["ic_days"] == 948, "Unexpected historical days")
        report["stages"][phase] = {}
        for key in scores:
            row = stats["stats"][key]
            for field in ["rank_ic", "gross_bp", "net_proxy_bp", "traded_per_leg_capital"]:
                np.testing.assert_allclose(row[field], ref["stats"][key][field], atol=1e-11, rtol=0)
            series = legacy[key].rename(columns={"spread_bp": "gross_bp", "after_cost_bp": "net_bp"})
            details[(phase, key)] = series
            report["stages"][phase][key] = {
                "rank_ic": row["rank_ic"],
                "gross_bp": row["gross_bp"],
                "net_bp": row["net_proxy_bp"],
                "traded": row["traded_per_leg_capital"],
                "missing": row["missing_leg_observations"],
            }
        print("Reproduced", phase, flush=True)

    start = max(entry["history"] for entry in plans["formulas"].values())
    days = calendar[start:-2]
    require(days.equals(legacy.index), "Do not remove signal days by realized return availability")
    report.update(first=str(days[0].date()), last=str(days[-1].date()), days=len(days))
    valid, size, residual = size_controls(scores, cap)
    market = prepare_market(bars, calendar, symbols, exits)
    allow = {
        "open": permissions(market),
        "rules": permissions(market, rules),
        "checked": permissions(market, band),
    }
    raw_ic, count = daily_rank_ic(scores, label)
    residual_ic, n2 = daily_rank_ic(residual, label)
    require(
        n2 == count and days.equals(raw_ic.index) and days.equals(residual_ic.index), "Incomparable IC"
    )
    report["ic_observations"] = count
    for stage, limit, exchange, adjust in [
        ("carry", "open", False, False),
        ("rules", "rules", False, False),
        ("checked", "checked", False, False),
        ("integrated", "checked", True, False),
        ("size_residual", "checked", True, True),
        ("local_only", "rules", True, False),
    ]:
        report["stages"][stage] = {}
        report["records"][stage] = {}
        for key, score in (residual if adjust else scores).items():
            goal = quintile_target(score, valid)
            daily, events, failures = replay(
                goal,
                size,
                market,
                allow[limit],
                start,
                exchange=exchange,
                trace=stage in ("integrated", "size_residual"),
            )
            daily["ic"] = (residual_ic if adjust else raw_ic)[key]
            require(daily.index.equals(days) and not daily.isna().any().any(), "Non-comparable dates")
            details[(stage, key)] = daily
            report["records"][stage][key] = events
            for item in failures:
                row = (
                    band.loc[(item["symbol"], item["opening"])]
                    if (item["symbol"], item["opening"]) in band.index
                    else None
                )
                reason = (
                    "missing"
                    if row is None
                    else "upper"
                    if row.at_upper
                    else "lower"
                    if row.at_lower
                    else row.reason
                )
                attempts.append(dict(stage=stage, factor=key, reason=reason, **item))
            avg = daily.mean(numeric_only=True)
            report["stages"][stage][key] = {
                "rank_ic": float(avg.ic),
                "gross_bp": float(avg.gross_bp),
                "traded": float(avg.traded),
                "net_bp": float(avg.net_bp),
                "break_even_bp": float(avg.gross_bp / avg.traded),
                "blocked_buy": int(daily.blocked_buy.sum()),
                "blocked_sell": int(daily.blocked_sell.sum()),
                "avg_long": float(avg.long),
                "avg_short": float(avg.short),
                "size_z": float(avg.size_z),
                "mean_abs_size_z": float(daily.size_z.abs().mean()),
                "mean_gap": float(avg.gap_l1),
                "conversion_total_bp": float(daily.conversion_bp.sum()),
            }
        print("Completed", stage, flush=True)

    failed = pd.DataFrame(attempts)
    failed.to_csv(output / "blocked.csv", index=False)
    report["blocked"] = {}
    if len(failed):
        for stage, rows in failed.groupby("stage"):
            report["blocked"][stage] = {
                key: group.reason.value_counts().to_dict() for key, group in rows.groupby("factor")
            }
    comparison = []
    for key in scores:
        before = details["before", key]
        full = details["integrated", key]
        diff = full.net_bp - before.net_bp
        year = (
            pd.DataFrame(
                {
                    "old_net_bp": before.net_bp,
                    "full_net_bp": full.net_bp,
                    "delta_bp": diff,
                    "ic": full.ic,
                    "size_net_bp": details["size_residual", key].net_bp,
                }
            )
            .groupby(days.year)
            .mean()
        )
        report["years"][key] = {str(y): r.to_dict() for y, r in year.iterrows()}
        # Descriptive Newey-West SE with five Bartlett lags on paired daily differences.
        x = (diff - diff.mean()).to_numpy()
        v = x @ x + 2 * sum((1 - lag / 6) * (x[lag:] @ x[:-lag]) for lag in range(1, 6))
        half = 1.96 * np.sqrt(max(0, v)) / len(x)
        phases = ["before", "members", "carry", "rules", "checked", "integrated", "size_residual"]
        steps = {
            stage: float((details[stage, key].net_bp - details[prev, key].net_bp).mean())
            for prev, stage in itertools.pairwise(phases)
        }
        steps["vendor_vs_local"] = float((full.net_bp - details["local_only", key].net_bp).mean())
        comparison.append(
            dict(
                factor=key,
                net_change_bp=float(diff.mean()),
                lower95=float(diff.mean() - half),
                upper95=float(diff.mean() + half),
                **steps,
            )
        )
    report["paired_changes_bp"] = comparison
    pd.DataFrame(comparison).to_csv(output / "changes.csv", index=False)
    pd.concat(details, names=["stage", "factor", "signal"]).to_csv(output / "daily.csv")
    summary = pd.DataFrame(
        [dict(stage=k, factor=f, **row) for k, g in report["stages"].items() for f, row in g.items()]
    )
    summary.to_csv(output / "metrics.csv", index=False)
    report["audit_refusals"] = dict(blocked)
    require(not set(blocked) - {"subprocess.Popen"}, "Unexpected operation")
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    from unified_report import render

    render(report, output / "comparison.html")
    print("Validated", output)


if __name__ == "__main__":
    main()
