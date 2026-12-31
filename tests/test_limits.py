import numpy as np
import pandas as pd
import pytest

from factor_evolution.data.limits import screen_limits


def sample(symbol="SH600000"):
    days = pd.bdate_range("2024-03-04", periods=14)
    idx = pd.MultiIndex.from_product([[symbol], days], names=["symbol", "date"])
    bars = pd.DataFrame(dict(open=10., preclose=10., trading=1, is_st=0), index=idx)
    return bars, days


@pytest.mark.parametrize("symbol,st,pct", [
    ("SH600000", 0, 10), ("SZ002001", 1, 5), ("SH603517", 1, 5),
    ("SH688126", 0, 20), ("SZ300750", 1, 20), ("SZ302132", 0, 20),
])
def test_price_bands_are_directional(symbol, st, pct):
    bars, days = sample(symbol)
    bars["is_st"] = st
    bars.loc[bars.index[5:7], "open"] = [10 + pct / 10, 10 - pct / 10]
    q = screen_limits(bars, days)
    assert q.index.equals(bars.index)
    assert q.unknown.iloc[:5].all() and q.estimated.iloc[5:].all()
    assert q.rate.iloc[5] == pct / 100
    assert q.at_upper.iloc[5] and q.at_lower.iloc[6]
    assert q.buy_allowed.iloc[5:8].tolist() == [False, True, True]
    assert q.sell_allowed.iloc[5:8].tolist() == [True, False, True]


def test_half_up_and_minimum_tick():
    bars, days = sample()
    bars.loc[bars.index[5:8], "preclose"] = [10.05, .03, .01]
    bars.loc[bars.index[5:8], "open"] = [11.06, .03, .01]
    q = screen_limits(bars, days)
    assert q.upper.iloc[5:8].tolist() == [11.06, .04, .02]
    assert q.lower.iloc[5:8].tolist() == [9.05, .02, .01]


def test_unknown_and_suspended_fail_closed():
    bars, days = sample()
    bars["limit_exception"] = False
    bars.loc[bars.index[5], "trading"] = 0
    bars.loc[bars.index[7], "limit_exception"] = True
    bars.loc[bars.index[8:11], "open"] = [11.01, 10.001, np.nan]
    bars.loc[bars.index[11], "preclose"] = 0
    bars.loc[bars.index[12], "is_st"] = np.nan
    q = screen_limits(bars, days)
    assert q.reason.iloc[5:13].tolist() == [
        "suspended", "resumption", "exception", "outside_band",
        "invalid_open", "invalid_open", "invalid_reference", "invalid_status",
    ]
    assert q[["unknown", "suspended", "estimated"]].sum(axis=1).eq(1).all()
    assert not q.loc[~q.estimated, ["buy_allowed", "sell_allowed"]].any().any()
    assert q.loc[~q.estimated, ["upper", "lower", "rate"]].isna().all().all()


def test_gap_resets_history_and_no_future_fields():
    first, days = sample()
    second, _ = sample("SZ000001")
    bars = pd.concat([first.drop(first.index[6]), second])
    q = screen_limits(bars, days)
    assert q.loc["SH600000"].unknown.iloc[6:11].all()
    assert q.loc["SH600000"].estimated.iloc[11]
    assert q.loc["SZ000001"].unknown.iloc[:5].all()
    altered = bars.assign(close=500., low=1., high=500., volume=0.)
    pd.testing.assert_frame_equal(q, screen_limits(altered, days))
    prefix = bars.index.get_level_values("date") <= days[8]
    pd.testing.assert_frame_equal(q[prefix], screen_limits(bars[prefix], days[:9]))
    with pytest.raises(ValueError):
        screen_limits(bars, days[:-1])


def test_unknown_board_and_unmodelled_year():
    bars, days = sample("BJ920001")
    assert screen_limits(bars, days).reason.eq("unsupported_board").all()
    later = days + pd.DateOffset(years=3)
    bars.index = pd.MultiIndex.from_product([["SH600000"], later], names=["symbol", "date"])
    assert screen_limits(bars, later).reason.eq("unsupported_date").all()


def test_ipo_dates_only_release_seasoned_names_at_start():
    old, days = sample()
    recent, _ = sample("SZ000001")
    unknown, _ = sample("SZ002001")
    bars = pd.concat([old.drop(old.index[1]), recent, unknown])
    listed = pd.Series({"SH600000": days[0] - pd.Timedelta(days=31), "SZ000001": days[0]})
    q = screen_limits(bars, days, ipo_dates=listed)
    assert q.loc["SH600000"].estimated.iloc[0]
    assert q.loc["SH600000"].unknown.iloc[1:6].all()
    assert q.loc["SH600000"].estimated.iloc[6]
    assert q.loc["SZ000001"].unknown.iloc[:5].all()
    assert q.loc["SZ002001"].unknown.iloc[:5].all()
    with pytest.raises(ValueError):
        screen_limits(bars, days, ipo_dates=pd.concat([listed, listed]))
