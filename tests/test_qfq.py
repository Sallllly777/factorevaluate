import numpy as np
import pandas as pd
import pytest

from factor_evolution.data import store
from factor_evolution.data.adjustments import adjusted_open_label, reference_chain
from factor_evolution.data.feeds import Feed
from factor_evolution.runner import run
from test_data import make_feed


def split_feed():
    days = pd.bdate_range("2024-03-04", periods=7)
    prices = [98, 100, 50, 51, 52, 51, 53]
    refs = [97, 98, 50, 50, 51, 51, 51]
    rows = []
    for i, day in enumerate(days):
        for symbol, price, pre in [("SH600000", prices[i], refs[i]), ("SZ000001", 65, 65)]:
            rows.append([symbol, day, price, price + 1, price - 1, price, pre, 100, 100 * price, 1])
    bars = pd.DataFrame(rows, columns=["symbol","date","open","high","low","close","preclose","volume","amount","trading"])
    return Feed(bars, days, ["SH600000","SZ000001"],
                {"market": "cn", "basis":"unadjusted", "source":"baostock"})


def test_raw_and_dynamic_snapshot(plain_dir):
    feed = split_feed()
    path = store.build(feed, plain_dir)
    m = store.manifest(path)
    assert m["adjustment"]["changes"] == 2 and "adj_factor" not in m["fields"]
    bars = pd.read_parquet(path / "bars.parquet")
    assert bars.close.loc["SH600000"].tolist() == [98, 100, 50, 51, 52, 51, 53]
    factors = store.factor_panel(path)
    np.testing.assert_allclose(factors.iloc[:, 0], [1,1,2,2,2,104/51,104/51])
    before = store.research_window(path, feed.sessions[1])
    after = store.research_window(path, feed.sessions[2])
    assert before["close"].iloc[-1, 0] == 100
    assert after["close"].iloc[:, 0].tolist() == [49, 50, 50]
    assert after["high"].iloc[1, 0] == 50.5
    assert after["volume"].iloc[1, 0] == 100 and after["amount"].iloc[1, 0] == 10000
    assert after["close"].iloc[-1, 1] == 65
    with pytest.raises(ValueError, match="Anchor"):
        store.research_window(path, "2024-03-02")
    with pytest.raises(ValueError):
        run(path, {"leak": "adj_factor"})
    opens = store.panels(path, ["open"], "parquet")["open"]
    returns = adjusted_open_label(opens, factors)
    assert returns.iloc[0, 0] == pytest.approx(0)
    assert returns.iloc[1, 0] == pytest.approx(.02)
    assert returns.iloc[-2:].isna().all().all()


def test_engine_asof_nested_and_native(plain_dir):
    feed = split_feed()
    path = store.build(feed, plain_dir)
    expr = {"d": "delta(close,1)", "l":"delay(open,1)", "m":"ts_mean(close,2)",
            "v":"ts_mean(volume,2)", "x":"ts_mean(cs_rank(close),2)",
            "double":"delay(delta(close,1),1)", "r":"ts_rank(close,2)"}
    raw, raw_report = run(path, expr, price_mode="source")
    adjusted, report = run(path, expr)
    via_qlib, _ = run(path, expr, "qlib")
    assert raw_report["formulas"]["d"]["cache_key"] != report["formulas"]["d"]["cache_key"]
    assert report["price_basis"] == "dynamic_qfq"
    assert raw["d"].iloc[2, 0] == -50 and adjusted["d"].iloc[2, 0] == 0
    assert adjusted["l"].iloc[2, 0] == 50 and adjusted["m"].iloc[2, 0] == 50
    assert adjusted["x"].iloc[2, 0] == .5 and adjusted["r"].iloc[2, 0] == .75
    assert adjusted["double"].iloc[2, 0] == 1
    for k in expr:
        pd.testing.assert_frame_equal(adjusted[k], via_qlib[k], check_exact=True)
    # A later change to a raw reference must not alter earlier signals.
    feed.bars.loc[feed.bars.date == feed.sessions[-1], "preclose"] = 25
    changed, _ = run(store.build(feed, plain_dir), expr)
    for k in expr:
        pd.testing.assert_frame_equal(changed[k].iloc[:-1], adjusted[k].iloc[:-1], check_exact=True)


def test_chain_through_suspension_and_gap_failure(plain_dir):
    feed = split_feed()
    feed.bars.loc[feed.bars.date == feed.sessions[2], "trading"] = 0
    path = store.build(feed, plain_dir)
    window = store.research_window(path, feed.sessions[3])
    assert window["close"].iloc[1, 0] == 50 and window["close"].iloc[2].isna().all()
    frame = feed.bars.set_index(["symbol", "date"]).sort_index()
    with pytest.raises(ValueError, match="gap"):
        reference_chain(frame.drop(("SH600000", feed.sessions[2])), feed.sessions)
    frame.loc[("SH600000", feed.sessions[2]), "preclose"] = 0
    with pytest.raises(ValueError, match="Invalid adjustment"):
        reference_chain(frame, feed.sessions)


def test_no_fallback_for_unavailable_chain(plain_dir):
    path = store.build(make_feed(), plain_dir)
    with pytest.raises(ValueError, match="adjustment chain"):
        run(path, {"a": "close"})
    assert run(path, {"a": "close"}, price_mode="source")[1]["price_basis"] == "unadjusted"
