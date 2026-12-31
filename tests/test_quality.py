import pandas as pd
import pytest

from factor_evolution.data import store
from factor_evolution.data.baostock_feed import _frame
from factor_evolution.data.quality import daily_quality, selection, constrained_targets
from factor_evolution.data.exits import check_exits
from factor_evolution.runner import run
from test_qfq import split_feed


def sample():
    feed = split_feed()
    feed.bars["is_st"] = 0
    feed.bars.loc[0, "is_st"] = 1
    return feed


def test_eligibility_reranks_and_keeps_pre_entry_history(plain_dir):
    path = store.build(sample(), plain_dir)
    formulas = {"rank": "cs_rank(close)", "lag":"delay(close,1)",
                "both":"ts_mean(cs_rank(close),2)"}
    base, ref = run(path, formulas)
    main, report = run(path, formulas, policy="no_st")
    assert base["rank"].iloc[0].tolist() == [1, .5]
    assert pd.isna(main["rank"].iloc[0,0])
    assert main["rank"].iloc[0,1] == 1
    assert main["lag"].iloc[1,0] == 98
    assert main["both"].iloc[1,1] == .75
    assert report["formulas"]["rank"]["cache_key"] != ref["formulas"]["rank"]["cache_key"]
    universe = base["rank"].notna()
    universe.iloc[0,0] = False
    external = run(path, formulas, membership=universe)[0]
    for k in formulas:
        pd.testing.assert_frame_equal(external[k], main[k])
    with pytest.raises(ValueError):
        run(path, formulas, membership=universe.iloc[:-1])


def test_quality_is_point_in_time():
    feed = sample()
    b = feed.bars.set_index(["symbol","date"]).sort_index()
    b.loc[("SH600000", feed.sessions[3]), "trading"] = 0
    b.loc[("SZ000001", feed.sessions[2]), "volume"] = 0
    b.loc[("SZ000001", feed.sessions[4]), ["close","high"]] = [80,81]
    b.loc[("SZ000001", feed.sessions[5]), ["preclose","open","high","low","close"]] = [80,80,81,79,80]
    b = b.drop(("SZ000001",feed.sessions[-1]))
    q = daily_quality(b, feed.sessions, feed.symbols)
    assert q.raw_jump_only.sum()==1 and q.large_move.sum()==1
    assert q.no_volume.sum()==1 and q.suspended.sum()==1 and q.missing.sum()==1
    assert q.resume.sum()==1
    assert selection(q,"no_st").sum().sum() == 10
    assert selection(q,"no_st_omit_large").sum().sum() == 9
    early = daily_quality(b[b.index.get_level_values("date")<=feed.sessions[3]],feed.sessions[:4],feed.symbols)
    pd.testing.assert_frame_equal(q.loc[early.index],early)


def test_frozen_position_survives_until_exit():
    target = pd.DataFrame({"x":[.2,0.,.3,.2]})
    trade = pd.DataFrame({"x":[True,False,True,True]})
    enter = pd.DataFrame({"x":[True,False,False,True]})
    expected = [.2,.2,0.,.2]
    assert constrained_targets(target, trade, enter).x.tolist() == expected


def test_exit_requires_known_dates_and_live_successor():
    feed = sample()
    b = feed.bars.set_index(["symbol","date"]).sort_index().drop(("SH600000", feed.sessions[-1]))
    event = dict(symbol="SH600000", into="SZ000001", type="exchange", source=[],
                 ratio=.5, listed="2024-03-12", delist="2024-03-12",
                 last_active="2024-03-11", last_bar="2024-03-11")
    ledger, missing = check_exits(b,[event],feed.sessions[-1])
    assert not missing and ledger[0]["conditional_value"]==32.5
    assert check_exits(b,[],feed.sessions[-1])[1]==["SH600000"]
    with pytest.raises(ValueError):
        check_exits(b,[dict(event,last_active="2024-03-08")],feed.sessions[-1])


def test_paginated_provider():
    class Result:
        fields = ["code"]
        error_code = "0"
        i = 0
        def next(self):
            return self.i < 2100
        def get_row_data(self):
            self.i += 1
            return [str(self.i)]
    assert _frame(Result()).code.iloc[-1] == "2100"
    broken = Result()
    broken.data = [None] * 2000
    with pytest.raises(RuntimeError,match="pagination"):
        _frame(broken)


def test_membership_switch_and_stale_versions():
    from factor_evolution.data.hs300 import membership_calendar
    days = pd.bdate_range("2024-03-08", periods=4)
    versions = {days[0]:{"A", "B"}, days[1]:{"B", "C"}}
    m = membership_calendar(versions, days)
    assert m.A.tolist() == [True,False,False,False]
    assert m.C.tolist() == [False,True,True,True]
    with pytest.raises(ValueError):
        membership_calendar({days[1]:{"A"}}, days)


def test_industry_snapshot_never_backfills(plain_dir):
    from factor_evolution.data.hs300 import industry_archive
    days = pd.bdate_range("2024-03-08", periods=4)
    out = plain_dir/"supplement"/"industry"
    out.mkdir(parents=True)
    df = pd.DataFrame({"code":["sh.600000"],"updateDate":["2024-03-08"],"industry":["A"]})
    df.to_csv(out/"2024-03-11.csv",index=False)
    m, _ = industry_archive(plain_dir,days,["SH600000"])
    assert pd.isna(m.iloc[0,0]) and m.iloc[1,0]=="A"
    df.updateDate = "2024-03-12"
    df.to_csv(out/"2024-03-11.csv",index=False)
    with pytest.raises(ValueError):
        industry_archive(plain_dir,days,["SH600000"])


def test_star_price_tick_matters():
    from factor_evolution.data.quality import star_move_review
    idx = pd.MultiIndex.from_product([["SH688126"],pd.bdate_range("2024-10-08", periods=2)], names=["symbol","date"])
    q = pd.DataFrame({"large_move":[True,True],"move":[.2002,.201]}, index=idx)
    bars = pd.DataFrame({"preclose":[18.98,18.98],"close":[22.78,22.79]},index=idx)
    result = star_move_review(q,bars)
    assert result.outside.tolist()==[False,True]
    assert result.at_bound.tolist()==[True,False]
