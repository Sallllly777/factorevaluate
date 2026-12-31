import numpy as np
import pandas as pd
import pytest

from factor_evolution.data.limits import screen_limits
from factor_evolution.data.vendor_limits import combine_limits
from factor_evolution.evaluation.replay import permissions, prepare_market, rebalance, replay
from factor_evolution.evaluation.scores import quintile_target, size_controls


def sample():
    days = pd.bdate_range("2025-01-06", periods=8, name="date")
    names = pd.Index(["SH600000", "SH600001"], name="symbol")
    idx = pd.MultiIndex.from_product([names, days])
    bars = pd.DataFrame(
        {
            "open": 10.0,
            "preclose": 10.0,
            "close": 10.0,
            "trading": 1.0,
            "adj_factor": 1.0,
            "is_st": 0.0,
        },
        index=idx,
    )
    return days, names, bars


def vendor_example():
    days, names, bars = sample()
    bars.loc[(names[0], days[2]), "trading"] = 0
    bars.loc[(names[0], days[3]), "open"] = 11.0
    rules = screen_limits(bars, days, pd.Series(pd.Timestamp("2010-01-01"), index=names))
    vendor = bars[["open", "preclose"]].rename(columns={"preclose": "prev_close"})
    vendor = vendor.assign(limit_up=11.0, limit_down=9.0)
    return days, names, bars, rules, vendor


def test_resumption_supplement_and_halt():
    days, names, bars, rules, vendor = vendor_example()
    pair = (names[0], days[3])
    out = combine_limits(bars, rules, vendor)
    assert rules.loc[pair, "unknown"] and out.loc[pair, "source"] == "supplement"
    assert out.loc[pair, "sell_allowed"] and not out.loc[pair, "buy_allowed"]
    assert not out.loc[(names[0], days[2]), "sell_allowed"]


def test_conflicts_zeros_and_fallback():
    days, names, bars, rules, vendor = vendor_example()
    vendor.loc[(names[0], days[3]), ["limit_up", "limit_down"]] = 0
    vendor.loc[(names[1], days[0]), "limit_up"] = 12.0
    vendor.loc[(names[1], days[1]), "open"] = 9.50
    out = combine_limits(bars, rules, vendor.iloc[:-1])
    assert out.loc[(names[0], days[3]), "source"] == "zero_pair"
    assert out.source.eq("conflict").sum() == 2
    assert not out.loc[out.unknown, ["sell_allowed", "buy_allowed"]].any().any()
    assert out.iloc[-1].source == "rule_only" and out.iloc[-1].buy_allowed
    with pytest.raises(ValueError):
        combine_limits(bars, rules, pd.concat([vendor] * 2))


def test_frozen_inventory_and_cover_direction():
    # Long cannot be sold and a short cannot be covered. Do not allocate twice.
    start = np.array([0.6, -0.8, 0.0, 0.0])
    target = np.array([0.0, 0.0, 1.0, -1.0])
    out, buy, sell = rebalance(
        start, target, np.array([1, 0, 1, 1], bool), np.array([0, 1, 1, 1], bool)
    )
    np.testing.assert_allclose(out, [0.6, -0.8, 0.4, -0.2])
    np.testing.assert_array_equal(buy, [False, True, False, False])
    np.testing.assert_array_equal(sell, [True, False, False, False])


def test_no_reallocation_of_blocked_buys():
    flag = np.array([False, True, True])
    out, _, _ = rebalance(np.zeros(3), np.array([0.5, 0.5, -1]), flag, ~np.zeros(3, bool))
    np.testing.assert_allclose(out, [0, 0.5, -1])


def test_size_residual_same_day_only():
    base = pd.DataFrame([[1, 2, 4, 5, 7, 8, 10, 12, 15, 17]] * 3, dtype=float)
    cap = np.exp(base / 5)
    eligible, z, residual = size_controls({"f": base.pow(2)}, cap)
    assert np.max(abs((residual["f"] * z).sum(axis=1))) < 1e-10
    assert np.max(abs(residual["f"].sum(axis=1))) < 1e-10
    cap.iloc[2, 0] = 3.0
    _, _, alt = size_controls({"f": base.pow(2)}, cap)
    pd.testing.assert_frame_equal(alt["f"].iloc[:2], residual["f"].iloc[:2])
    goal = quintile_target(base, eligible)
    np.testing.assert_allclose(goal.iloc[0], [-0.5, -0.5, 0, 0, 0, 0, 0, 0, 0.5, 0.5])
    cap.iloc[0, 1] = np.nan
    with pytest.raises(ValueError):
        size_controls({"f": base}, cap)


def test_exit_with_credit_and_unknown_scenario():
    days, names, bars = sample()
    bars.loc[(names[0], days[2:]), "trading"] = 0
    bars.loc[(names[1], days[5:]), "open"] = 22.0
    event = {
        "symbol": names[0],
        "into": names[1],
        "record_date": days[3],
        "type": "exchange",
        "ratio": 0.5,
        "listed": days[5],
        "last_active": days[1],
    }
    market = prepare_market(bars, days, names, [event])
    goal = pd.DataFrame(0.0, index=days, columns=names)
    goal.iloc[0, 0] = 1.0
    daily, ledger, _ = replay(goal, goal, market, permissions(market), 0, trace=True)
    assert daily.iloc[0].net_bp == pytest.approx(-5.0)
    assert daily.iloc[3].conversion_bp == pytest.approx(1000.0)
    assert daily.iloc[4].traded == pytest.approx(1.1)
    assert daily.net_bp.sum() == pytest.approx(989.5)
    assert len(ledger) == 2
    frozen, _, _ = replay(goal, goal, market, permissions(market), 0, exchange=False)
    assert frozen.net_bp.sum() == pytest.approx(-5.0) and frozen.long.eq(1.0).all()


def test_cash_option_is_not_a_payment():
    days, names, bars = sample()
    bars.loc[(names[0], days[2:]), "trading"] = 0
    event = {
        "symbol": names[0],
        "record_date": days[3],
        "type": "cash_option",
        "conditional_cash": 15.0,
    }
    market = prepare_market(bars, days, names, [event])
    goal = pd.DataFrame(0.0, index=days, columns=names)
    goal.iloc[0, 0] = 1.0
    daily, ledger, _ = replay(goal, goal, market, permissions(market), 0)
    assert daily.long.eq(1.0).all() and daily.net_bp.sum() == pytest.approx(-5.0)
    assert len(ledger) == 1 and ledger[0]["weight"] == 1.0


def test_signal_and_return_timing_with_ex_date():
    days, names, bars = sample()
    bars.loc[(names[0], days[2:]), "open"] = 5.5
    bars.loc[(names[0], days[2:]), "adj_factor"] = 2.0

    def calc(frame):
        mkt = prepare_market(frame, days, names, [])
        goal = pd.DataFrame(0.0, index=days, columns=names)
        goal.iloc[0, 0] = 1.0
        return replay(goal, goal, mkt, permissions(mkt), 0)[0]

    daily = calc(bars)
    assert daily.iloc[0].gross_bp == pytest.approx(1000.0)
    assert daily.iloc[1].traded == pytest.approx(1.1)
    bars.loc[(names[1], days[4:]), "open"] = 37.0
    pd.testing.assert_frame_equal(daily.iloc[:2], calc(bars).iloc[:2])
    bars.loc[(names[0], days[1]), "is_st"] = 1
    assert calc(bars).traded.sum() == 0
