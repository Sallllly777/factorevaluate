import pandas as pd
import pytest
from factor_evolution.data.supplements import (
    turnover_proxy, report_versions, reports_asof, adjustment_check,
)


def test_observed_versions_and_no_retroactive_restatement():
    src = pd.DataFrame({
        "symbol":["A","A","A"],"statDate":["2023-12-31","2024-03-31","2023-12-31"],
        "pubDate":["2024-04-26","2024-04-26","2024-05-05"],
        "retrieved_at":["2024-04-29T02:00Z","2024-04-26T03:00Z","2024-05-06T01:00Z"],
        "netProfit":[12,7,10]})
    sessions = pd.to_datetime(["2024-04-26","2024-04-29","2024-04-30","2024-05-06","2024-05-07"])
    versions = report_versions(src,sessions)
    assert reports_asof(versions,"2024-04-26").empty
    assert reports_asof(versions,"2024-04-29").netProfit.tolist()==[7]
    assert reports_asof(versions,"2024-05-06").netProfit.tolist()==[12,7]
    assert reports_asof(versions,"2024-05-07").netProfit.tolist()==[10,7]
    proxy = report_versions(src,sessions,use_publication_proxy=True)
    assert reports_asof(proxy,"2024-04-29").netProfit.tolist()==[12,7]
    with pytest.raises(ValueError):
        report_versions(pd.concat([src,src]),sessions)


def test_current_vendor_history_cannot_masquerade_as_pit():
    src = pd.DataFrame([dict(symbol="A",statDate="2024-03-31",pubDate="2024-04-30",
                             retrieved_at="2026-12-26T08:00:00Z")])
    d = pd.bdate_range("2024-04-01","2025-12-31")
    assert report_versions(src,d).eligible_from.isna().all()
    assert report_versions(src,d,use_publication_proxy=True).eligible_from.notna().all()


def test_float_shares_are_only_an_estimate():
    x = pd.DataFrame({"symbol":["A"]*3,"date":pd.date_range("2024-01-01",periods=3),
                      "turn":["1","0",""],"close":[3]*3,"volume":[100,100,0],"tradestatus":[1,1,0]})
    b = x.rename(columns={"tradestatus":"trading"}).set_index(["symbol","date"])
    result = turnover_proxy(b,x)
    assert result.float_mv_est_cny.iloc[0]==30000
    assert result.float_mv_est_cny.iloc[1:].isna().all()
    with pytest.raises(ValueError):
        turnover_proxy(b,x.assign(close=7))


def test_reference_chain_counts_only_changes():
    dates = pd.date_range("2024-01-01",periods=5)
    b = pd.DataFrame(dict(close=[8,4,4,2,1],preclose=[8,4,4,2,1]),
        index=pd.MultiIndex.from_product([["A"],dates],names=["symbol","date"]))
    rows = pd.DataFrame({"symbol":["A"]*3,"dividOperateDate":dates[1:4],"backAdjustFactor":[2.,2.,4.]})
    result=adjustment_check(b,rows)
    assert result.status.tolist()==["first_date_only","unchanged_level","ratio_match","quote_only"]
    with pytest.raises(ValueError):
        adjustment_check(b,pd.concat([rows,rows]))


def test_membership_corrections_keep_late_evidence_in_audit_only():
    from factor_evolution.data.hs300 import reconcile_membership
    dates = pd.bdate_range("2024-03-04",periods=4)
    mask = pd.DataFrame({"A":True,"B":False},index=dates)
    e = dict(id="e",status="verified",effective="2024-03-04",until="2024-03-07",
             evidence_date="2024-03-05",add=["B"],remove=["A"])
    safe, log = reconcile_membership(mask,[e])
    assert log[0]["positions"] == 1
    assert safe.B.tolist()==[False,False,True,False]
    audit, _ = reconcile_membership(mask,[e],historical_audit=True)
    assert audit.B.tolist()==[True,True,True,False]
    assert mask.A.all()
    with pytest.raises(ValueError):
        reconcile_membership(audit,[e])


def test_legacy_levels_reset_on_renaming():
    from factor_evolution.data.supplements import include_previous_codes
    dates = pd.date_range("2024-01-01",periods=3)
    b = pd.DataFrame(dict(close=[8,4,4],preclose=[8,4,4]),
        index=pd.MultiIndex.from_product([["A"],dates],names=["symbol","date"]))
    current = pd.DataFrame([dict(symbol="A",code="a",dividOperateDate=dates[2],backAdjustFactor=1)])
    old = pd.DataFrame([dict(symbol="B",code="b",dividOperateDate=dates[1],backAdjustFactor=3)])
    change = dict(previous="B",canonical="A",announced=dates[1],effective=dates[2],source="notice")
    data = include_previous_codes(current,old,[change])
    assert adjustment_check(b,data).previous.isna().all()
    with pytest.raises(ValueError):
        include_previous_codes(current,old.assign(dividOperateDate=dates[2]),[change])


def test_public_records_require_issuer_reference():
    from factor_evolution.data.supplements import filing_versions
    with pytest.raises(ValueError):
        filing_versions([{"symbol":"A","pubDate":"2022-01-01"}],pd.bdate_range("2022-01-03",periods=3))
