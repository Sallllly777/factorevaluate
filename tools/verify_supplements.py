"""Offline audit of all six readiness items. No manual data correction in signal paths."""
from datetime import datetime
from pathlib import Path
import argparse
import json

from offline_guard import install


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial-turn",action="store_true",help="Diagnostic during collection only")
    args = ap.parse_args()
    blocked = install()
    import numpy as np
    import pandas as pd

    from factor_evolution.data import store
    from factor_evolution.data.hs300 import reconcile_membership
    from factor_evolution.data.limits import screen_limits
    from factor_evolution.data.exits import check_exits, settle_exit
    from factor_evolution.data.supplements import (read_responses, turnover_proxy, adjustment_check,
                                                   report_versions,reports_asof)
    from factor_evolution.data.feeds import _cn
    from factor_evolution.data.adjustments import adjusted_open_label
    from factor_evolution.runner import run
    from cn_diagnostics import diagnostic

    dest = Path(".local/runs") / datetime.now().strftime("supplements-%Y%m%d-%H%M%S")
    dest.mkdir(parents=True, exist_ok=False)
    print(dest,flush=True)
    evidence = Path(".local/bao-2022/supplement/evidence-v1")
    prior = read("reports/hs300_coverage.json")
    root = Path(".local/snapshots")/prior["union"]["snapshot"]
    meta = store.manifest(root)
    bars = pd.read_parquet(root/"bars.parquet")
    factors = store.factor_panel(root)
    dates, names = factors.index, meta["symbols"]
    assert len(names) == 426 and len(dates) == 969 and len(bars)==408618
    master = read_responses(evidence/"basic","query_stock_basic").set_index("symbol")
    if not master.index.is_unique or set(names) - set(master.index):
        raise ValueError("Ambiguous security identifiers")
    master = master.reindex(names)
    listed = pd.to_datetime(master.ipoDate,errors="coerce")
    end = pd.to_datetime(master.outDate,errors="coerce")
    first = bars.reset_index().groupby("symbol").date.min()
    master.to_csv(dest/"securities.csv")
    report = dict(snapshot=meta["id"],dates=meta["session_range"],symbols=len(names),rows=len(bars),
                  partial_turn=args.partial_turn, known_ipo=int(listed.notna().sum()),
                  later_first_bar=int((first>dates[0]).sum()),
                  matched_ipo=int(((first>dates[0]) & first.eq(listed)).sum()))
    print("Security master", report,flush=True)
    from hashlib import sha256
    members = pd.read_parquet(".local/runs/hs300-20261225-204332/members.parquet")
    assert members.index.equals(dates) and list(members.columns)==names
    assert sha256(members.to_numpy().tobytes()).hexdigest() == meta["membership_hash"]
    events = read("contracts/hs300_events.json")["events"]
    report["membership"] = {}
    observed = bars.close.unstack("symbol").notna()
    for key in ["supplier","research","audit_only"]:
        mask, log = (members,[]) if key=="supplier" else reconcile_membership(
            members,events,historical_audit=key=="audit_only")
        assert mask.sum(axis=1).eq(300).all()
        missing = mask & ~observed
        stats = dict(days_changed=int(mask.ne(members).any(axis=1).sum()),
                     replaced_slots=int((mask & ~members).sum().sum()),events=log,
                     missing_bars=int(missing.sum().sum()),
                     missing_by_symbol={s:int(n) for s,n in missing.sum().items() if n})
        report["membership"][key] = stats
        if key=="research":
            safe = mask
        if key!="supplier":
            mask.to_parquet(dest/("members_"+key+".parquet"))
        print(key, stats,flush=True)
    # Daily execution screen on only raw opening information.
    trade = screen_limits(bars,dates,ipo_dates=listed)
    assert (trade.estimated.astype(int)+trade.suspended+trade.unknown).eq(1).all()
    assert not trade.loc[trade.at_upper,"buy_allowed"].any()
    assert not trade.loc[trade.at_lower,"sell_allowed"].any()
    trade.to_parquet(dest/"opening.parquet")
    subset = safe.T.stack().reindex(trade.index)
    def counts(x):
        return dict(rows=len(x),reasons=x.reason.value_counts().to_dict(),
                    at_upper=int(x.at_upper.sum()),at_lower=int(x.at_lower.sum()),
                    unknown=int(x.unknown.sum()),estimated=int(x.estimated.sum()))
    report["opening"] = dict(all=counts(trade),members=counts(trade[subset]))
    print("Open",report["opening"],flush=True)
    # Account credit is never imputed in the default scenario.
    exits = read("contracts/cn_exits_2025.json")
    audit, unreviewed = check_exits(bars,exits,dates[-1])
    assert not unreviewed
    report["exits"] = []
    for e in exits:
        assert end.loc[e["symbol"]] == pd.Timestamp(e["delist"])
        assumptions = dict(credited_on=e["listed"]) if e["type"]=="exchange" else dict(accepted_shares=100)
        report["exits"].append(dict(code=e["symbol"],delist=e["delist"],
            no_account_proof=settle_exit(e,100,dates[-1]),scenario=assumptions,
            if_assumed=settle_exit(e,100,dates[-1],**assumptions)))
    # A price adjustment is evidence of a basis change, not an instruction to pay a dividend.
    records = read_responses(evidence/"adjust","query_adjust_factor",expected=names)
    from factor_evolution.data.supplements import include_previous_codes
    legacy = read_responses(evidence/"legacy","query_adjust_factor")
    combined = include_previous_codes(records,legacy,read("contracts/symbol_history.json"))
    comp = adjustment_check(bars,combined)
    comp.to_csv(dest/"adjustments.csv")
    report["actions"] = dict(queries=len(names),rows=len(records),legacy_rows=len(legacy),with_rows=records.symbol.nunique(),
                              classifications=comp.status.value_counts().to_dict())
    dividends = read_responses(evidence/"dividend","query_dividend_data")
    dividends.to_csv(dest/"dividend_sample.csv",index=False)
    report["actions"]["dividend_sample_rows"] = len(dividends)
    report["actions"]["verified"] = []
    initialized = comp.loc[comp.status.eq("provider_only")].reset_index()
    initialized["matches_listing"] = initialized.date.eq(initialized.symbol.map(listed))
    report["actions"]["provider_only_at_ipo"] = int(initialized.matches_listing.sum())
    review = comp[comp.status.isin(["provider_only","quote_only","ratio_review"])].reset_index()
    review = review[~review.date.eq(review.symbol.map(listed))]
    review.to_csv(dest/"adjustments_review.csv",index=False)
    report["actions"]["review_keys"] = [f"{s} {d.date()}" for s,d in zip(review.symbol,review.date)]
    from decimal import Decimal, ROUND_HALF_UP
    for e in read("contracts/verified_actions.json"):
        sym, day = e["symbol"], pd.Timestamp(e["ex_date"])
        row = bars.loc[(sym,day)]
        prior_close = bars.loc[sym].close.shift().loc[day]
        ref = (Decimal(str(prior_close))-Decimal(str(e["gross_cash_per_share"]))).quantize(
               Decimal(".01"),rounding=ROUND_HALF_UP)
        assert ref == Decimal(str(row.preclose))
        has_sample = bool((dividends.symbol.eq(sym)&dividends.dividOperateDate.str.startswith(e["ex_date"][:4])).any())
        report["actions"]["verified"].append(dict(e,prior_close=float(prior_close),
            reference=float(row.preclose),adjustment_class=comp.loc[(sym,day),"status"],
            found_in_dividend_sample=bool((dividends.symbol.eq(sym)&dividends.dividOperateDate.eq(e["ex_date"])).any())
                                     if has_sample else None))
    print("Actions",report["actions"],flush=True)
    # Strict PIT uses time of first observation of this exact version, not report period.
    financial = read_responses(evidence/"profit","query_profit_data")
    strict = report_versions(financial,dates)
    proxy = report_versions(financial,dates,use_publication_proxy=True)
    strict.to_parquet(dest/"reports_strict.parquet")
    proxy.to_parquet(dest/"reports_proxy_only.parquet")
    report["financial"] = dict(companies=financial.symbol.nunique(),records=len(financial),
          periods=sorted(financial.statDate.unique()),strict_eligible=len(reports_asof(strict,dates[-1])),
          proxy_eligible=len(reports_asof(proxy,dates[-1])))
    from factor_evolution.data.supplements import filing_versions
    filings = filing_versions(read("contracts/disclosure_sample.json"),dates)
    filings.to_parquet(dest/"issuer_sample.parquet")
    restated = filings[filings.statDate.eq("2022-12-31")]
    check = restated[restated.version.eq("comparative_restated")].iloc[0]
    before = reports_asof(restated, check.pubDate).iloc[0].attributable_profit_cny
    after = reports_asof(restated, check.eligible_from).iloc[0].attributable_profit_cny
    assert before == "62716443738.27" and after == "62717467870.12"
    report["financial"]["filings_sample"] = dict(symbol="SH600519",documents=filings.source.nunique(),
        observations=len(filings),periods=filings.period.nunique(),previous=before,
        restated=after,restatement_eligible_from=str(check.eligible_from.date()))
    print("Reports",report["financial"],flush=True)
    turn = read_responses(evidence/"turn","query_history_k_data_plus",expected=None if args.partial_turn else names)
    symbols = sorted(turn.symbol.unique())
    sample = bars.loc[symbols]
    cap = turnover_proxy(sample,turn)
    cap.to_parquet(dest/"estimated_float_mv.parquet")
    valid = cap.float_mv_est_cny.notna()
    assert valid.sum()>0 and np.isfinite(cap.float_mv_est_cny[valid]).all()
    report["capitalization"] = dict(tickers=len(symbols),rows=len(cap),active=int(cap.active.sum()),
        estimates=int(valid.sum()),missing_live=int((cap.active & ~valid).sum()),
        small_denominators=int(cap.small_denominator.sum()))
    # Ex post unit check only, not a feature with the report backdated to period end.
    comparisons = []
    for r in financial.itertuples():
        t = dates[dates<=pd.Timestamp(r.statDate)][-1]
        estimated = cap.loc[(r.symbol,t),"float_shares_est"]
        comparisons.append(dict(symbol=r.symbol,period=r.statDate,quote=str(t.date()),
          published=r.pubDate,estimate=estimated,reported=float(r.liqaShare),
          relative_error=estimated/float(r.liqaShare)-1))
    compare = pd.DataFrame(comparisons)
    compare.to_csv(dest/"shares_check.csv",index=False)
    report["capitalization"].update(checks=int(compare.relative_error.notna().sum()),
        median_abs_error=float(compare.relative_error.abs().median()),
        max_abs_error=float(compare.relative_error.abs().max()))
    print("Market cap",report["capitalization"],flush=True)
    if not args.partial_turn:
        formulas = read("reports/cn_daily_validation.json")["formulas"]
        signals,_ = run(root,formulas,membership=safe,policy="no_st")
        label = adjusted_open_label(store.panels(root,["open"],"parquet")["open"],factors)
        stats, daily = diagnostic(signals,label)
        daily.to_csv(dest/"research_diagnostic.csv")
        report["unconstrained_research_diagnostic"] = stats
    report["audit_refusals"] = dict(blocked)
    if set(blocked)-{"subprocess.Popen"}:
        raise RuntimeError("Unexpected operation")
    (dest/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print("Verified",dest,flush=True)


if __name__=="__main__":
    main()
