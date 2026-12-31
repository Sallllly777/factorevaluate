"""Pinned quality experiment, no requests, using the exact pre-policy 217-stock snapshot."""
import json
from pathlib import Path
from datetime import datetime

from offline_guard import install


def main():
    refused = install()
    import pandas as pd
    import numpy as np
    from cn_diagnostics import diagnostic, common_mask
    from factor_evolution.data import store
    from factor_evolution.data.adjustments import adjusted_open_label
    from factor_evolution.data.quality import daily_quality, summarize, POLICIES, selection
    from factor_evolution.data.exits import check_exits
    from factor_evolution.runner import run, save

    dest = Path(".local/runs") / datetime.now().strftime("quality-%Y%m%d-%H%M%S")
    dest.mkdir(parents=True, exist_ok=False)
    print(dest, flush=True)
    old = json.loads(Path("reports/dynamic_qfq_validation.json").read_text(encoding="utf8"))
    formulas = json.loads(Path("reports/cn_daily_validation.json").read_text(encoding="utf8"))["formulas"]
    path = Path(".local/snapshots") / old["snapshot"]
    meta = store.manifest(path)
    bars = pd.read_parquet(path / "bars.parquet")
    factors = store.factor_panel(path)
    opens = store.panels(path, ["open"], "parquet")["open"]
    labels = adjusted_open_label(opens, factors)
    q = daily_quality(bars, opens.index, meta["symbols"])
    assert len(meta["symbols"]) == 217
    pd.testing.assert_frame_equal(q.active.unstack("symbol"), opens.notna())
    cut = opens.index[483]
    early = daily_quality(bars[bars.index.get_level_values("date") <= cut], opens.index[:484], meta["symbols"])
    pd.testing.assert_frame_equal(early, q.loc[early.index])
    q.to_parquet(dest / "flags.parquet")
    flags = q.drop(columns="move")
    flags.groupby(level="date").sum().to_csv(dest / "daily.csv")
    flags.groupby(level="symbol").sum().to_csv(dest / "symbols.csv")
    q[q.large_move | q.invalid_reference | q.raw_jump_only].join(
        bars[["close", "preclose", "volume"]]).to_csv(dest / "review.csv")
    events = json.loads(Path("contracts/cn_exits_2025.json").read_text())
    ledger, unknown = check_exits(bars, events, opens.index[-1])
    assert not unknown
    from cn_exit_diagnostics import delayed_outcomes, cohort_table
    later, scenario = delayed_outcomes(opens, factors, ledger)
    np.testing.assert_allclose(later.where(labels.notna()), labels, atol=1e-12, equal_nan=True)
    summary = dict(snapshot=meta["id"], dates=meta["session_range"], calendar=meta["sessions"],
                   universe=217, formulas=formulas, quality=summarize(q), exits=ledger,
                   st_rows=q[q.st].groupby(level="symbol").size().to_dict(),
                   jump_counts=q[q.large_move].groupby(level="symbol").size().to_dict(),
                   policies={}, prefix_days=484)
    from factor_evolution.data.quality import star_move_review
    review = star_move_review(q, bars)
    review.to_csv(dest / "star_check.csv")
    summary["star_screen"] = dict(rows=len(review), outside=int(review.outside.sum()),
                                  at_bound=int(review.at_bound.sum()),
                                  counts_by_day={str(k.date()):int(v) for k,v in review.groupby(level="date").size().items()})
    series_map = {}
    for policy in POLICIES:
        batch, report = run(path, formulas, policy=policy)
        save(batch, report, dest / policy)
        stats, daily = diagnostic(batch, labels)
        series_map[policy] = daily
        daily.to_csv(dest / (policy+".csv"))
        if policy == "baseline":
            reference = old["comparison"]["qfq_linked"]
            assert stats == reference, "Original experiment did not reproduce"
            baseline = batch
        else:
            expect = common_mask(baseline) & selection(q, policy)
            pd.testing.assert_frame_equal(common_mask(batch), expect)
            stats["changed_common_scores"] = {k:int(((v-baseline[k]).abs()>1e-10).sum().sum())
                                              for k,v in batch.items()}
        stats["eligibility_sha256"] = report["selection_sha256"]
        # Distinguish an unavailable entry, a blocked exit and a terminal suspension.
        valid = common_mask(batch)
        n = valid.sum(axis=1)
        k = n // 5
        for key, v in batch.items():
            rank = v.where(valid).rank(axis=1, method="first")
            chosen = (rank.le(k,axis=0) | rank.gt(n-k,axis=0)).loc[daily.index]
            entered = chosen & opens.shift(-1).loc[daily.index].notna()
            blocked = entered & opens.shift(-2).loc[daily.index].isna()
            a = stats["stats"][key]
            a["cohort"] = cohort_table(rank, k, daily.index, opens, labels, later, scenario, ledger)
            a["no_entry"] = int((chosen & ~entered).sum().sum())
            a["no_exit"] = int(blocked.sum().sum())
            a["terminal_exits"] = [e["symbol"] for e in ledger if
                blocked[e["symbol"]].get(opens.index[opens.index.get_loc(pd.Timestamp(e["last_active"])) - 1], False)]
            assert a["no_entry"] + a["no_exit"] == a["missing_leg_observations"]
        summary["policies"][policy] = stats
        print(policy, stats["common_observations"], flush=True)
    # Isolate the effect of excluding observations vs reranking existing scores.
    main_stats = summary["policies"]["no_st"]
    same = {k:v.where(selection(q, "no_st")) for k,v in baseline.items()}
    matched, _ = diagnostic(same, labels)
    summary["matched_pre_ic"] = {k: a["rank_ic"] for k,a in matched["stats"].items()}
    delta = series_map["no_st"] - series_map["baseline"]
    delta.to_csv(dest / "daily_difference.csv")
    for name in formulas:
        x = delta[name]["ic"]
        main_stats["stats"][name]["days_ic_changed"] = int((x.abs()>1e-12).sum())
        np.testing.assert_allclose(x.mean(), main_stats["stats"][name]["rank_ic"] -
                                    reference["stats"][name]["rank_ic"], atol=1e-12)
    summary["audit_refusals"] = dict(refused)
    if set(refused) - {"subprocess.Popen"}:
        raise RuntimeError("Unexpected operation")
    (dest/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False), encoding="utf8")
    print("Verified", dest, summary["quality"], flush=True)


if __name__ == "__main__":
    main()
