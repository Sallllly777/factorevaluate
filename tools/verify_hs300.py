"""Verify quote coverage and cross-check the frozen subset on the larger snapshot."""
import json
from pathlib import Path
from datetime import datetime
from offline_guard import install


def main():
    refused = install()
    import pandas as pd
    from factor_evolution.data import store
    from factor_evolution.data.hs300 import hs300_archive, industry_archive
    from factor_evolution.data.quality import daily_quality, summarize
    from factor_evolution.data.exits import check_exits
    from factor_evolution.data.adjustments import adjusted_open_label
    from factor_evolution.runner import run
    from cn_diagnostics import diagnostic

    path = Path(".local/bao-2022")
    snapshots = Path(".local/snapshots")
    dest = Path(".local/runs") / datetime.now().strftime("hs300-%Y%m%d-%H%M%S")
    dest.mkdir(parents=True, exist_ok=False)
    print(dest, flush=True)
    base, union, members, index, lookup = hs300_archive(path)
    assert members.sum(axis=1).eq(300).all()
    print(len(union.symbols), "symbols", len(union.bars), "rows", flush=True)
    members.to_parquet(dest / "members.parquet")
    index.to_parquet(dest / "index.parquet")
    updates = members.ne(members.shift()).any(axis=1)
    report = dict(first=str(index.index[0].date()), last=str(index.index[-1].date()), days=len(index),
                  index_rows=len(index), member_queries=len(lookup), versions=len(set(lookup.values())),
                  max_report_age_days=max(int((d - lookup[d]).days) for d in lookup),
                  mask_dates=[str(x.date()) for x in members.index[updates]],
                  changes={str(d.date()):int(n) for d,n in (members & ~members.shift(fill_value=False)).sum(axis=1).items() if n})
    prior = json.loads(Path("reports/dynamic_qfq_validation.json").read_text(encoding="utf8"))
    old = pd.read_parquet(snapshots / prior["snapshot"] / "bars.parquet")
    for name, feed in [("start",base),("union",union)]:
        snap = store.build(feed, snapshots)
        meta = store.manifest(snap)
        bars = pd.read_parquet(snap/"bars.parquet")
        pd.testing.assert_frame_equal(bars.loc[old.index],old,check_exact=True)
        q = daily_quality(bars, members.index, meta["symbols"])
        report[name] = dict(snapshot=meta["id"], symbols=len(feed.symbols), quality=summarize(q),
                            identical_prior_rows=len(old))
        print(name, report[name], flush=True)
    ledger = json.loads(Path("contracts/cn_exits_2025.json").read_text())
    _, report["unreviewed_early_end"] = check_exits(bars,ledger,index.index[-1])
    member_q = q.loc[members.T.stack().rename_axis(["symbol","date"])]
    report["member_quality"] = summarize(member_q)
    report["member_missing_by_symbol"] = member_q[member_q.missing].groupby(level="symbol").size().to_dict()
    member_q[member_q.missing].to_csv(dest / "missing_members.csv")
    first = bars.reset_index().groupby("symbol").date.min()
    report["late_starts"] = int((first>index.index[0]).sum())
    report["late_start_absences"] = int(sum(index.index.get_loc(v) for v in first))
    report["early_end_absences"] = int(q.missing.sum())-report["late_start_absences"]
    industry, stamps = industry_archive(path, members.index, members.columns)
    industry.to_parquet(dest / "industry.parquet")
    industry_missing = members & industry.isna()
    industry_missing.sum(axis=1).to_csv(dest / "missing_industry_count.csv",header=["members_without_classification"])
    missing_counts = industry_missing.sum(axis=0)
    target = pd.Series(members.index)
    expected = sorted({target.iloc[0], *target.groupby(target.dt.to_period("M")).last()})
    if list(stamps) != expected:
        raise ValueError("Incomplete industry calendar. Resume tools/extend_bao.py --online extra")
    report["industry"] = dict(samples=len(stamps),last=str(stamps[-1].date()), expected=len(expected),
        missing_by_member={sym:int(count) for sym,count in missing_counts.items() if count},
        coverage=float((members & industry.notna()).sum().sum()/members.sum().sum()),
        missing_samples=[str(x.date()) for x in expected if x not in stamps],
        nonmissing_member_days_through_last=int((members & industry.notna()).loc[:stamps[-1]].sum().sum()))
    formulas = json.loads(Path("reports/cn_daily_validation.json").read_text(encoding="utf8"))["formulas"]
    signals, _ = run(snap, formulas, membership=members, policy="no_st")
    label = adjusted_open_label(store.panels(snap, ["open"], "parquet")["open"],store.factor_panel(snap))
    stats, daily = diagnostic(signals,label)
    report["provider_proxy_no_st"] = stats
    daily.to_csv(dest/"provider_proxy.csv")
    report["audit_refusals"] = dict(refused)
    if set(refused) - {"subprocess.Popen"}:
        raise RuntimeError("Unexpected operation")
    (dest/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print("Verified", dest, report["member_quality"], flush=True)


if __name__ == "__main__":
    main()
