import json

import numpy as np
import pandas as pd
import pytest

from factor_evolution.data import feeds, store
from factor_evolution.data.audit import compare
from factor_evolution.data.schema import validate
from factor_evolution.runner import run, save


def make_feed(offset=0):
    sessions = pd.bdate_range("2022-01-10", periods=9)
    names = ["SH600000", "SZ000001"]
    values = []
    for i, day in enumerate(sessions):
        for j, name in enumerate(names):
            if (j and i in (0, 4)) or (not j and i == 4):
                continue
            price = 10 + i / 4 + j + offset
            live = int(i != 6 or j != 0)
            values.append(
                [day, name, price, price + 1, price - 1, price + 0.25, 33211234.0 if live else 0, live]
            )
    bars = pd.DataFrame(values, columns=["date", "symbol", *feeds.OHLC, "volume", "trading"])
    return feeds.Feed(
        bars, sessions, names, {"source": "synthetic", "market": "cn", "basis": "unadjusted"}
    )


def test_round_trip_calendar_gaps_replay_and_corruption(plain_dir):
    a = store.build(make_feed(), plain_dir)
    assert store.build(make_feed(), plain_dir) == a
    b = store.build(make_feed(1), plain_dir)
    assert a != b
    meta = store.manifest(a)
    assert meta["absent"] == 3 and meta["inactive"] == 1
    p = store.panels(a)
    v = store.panels(a, backend="parquet")
    q = store.panels(b)
    assert np.isclose(q["open"].iloc[0, 0] - p["open"].iloc[0, 0], 1)
    assert p["close"].iloc[4].isna().all()
    assert np.isnan(p["close"].iloc[6, 0]) and np.isnan(p["open"].iloc[0, 1])
    for field, x in p.items():
        pd.testing.assert_frame_equal(x, v[field].astype("<f4").astype(float))
    with pytest.raises(ValueError):
        store.panels(a, ["label"])
    label = store.open_to_open_label(v["open"])
    assert label.iloc[-2:].isna().all().all()
    assert label.iloc[2:4].isna().all().all()
    assert label.iloc[0, 0] == pytest.approx(10.50 / 10.25 - 1)
    (a / "qlib/calendars/day.txt").write_text("changed")
    with pytest.raises(ValueError, match="integrity"):
        store.manifest(a)


def test_qlib_native_windows(plain_dir):
    path = store.build(make_feed(), plain_dir)
    names = ["ts_mean", "ts_std", "ts_sum", "ts_rank", "delta", "delay"]
    formulas = {name: f"{name}(close,3)" for name in names}
    formulas["nested"] = "cs_rank(ts_mean(close,3))"
    actual, report = run(path, formulas, "qlib", price_mode="source")
    expected, other = run(path, formulas, price_mode="source")
    assert report["native_nodes"] == 6 and report["ops_computed"] == 7
    for k, x in actual.items():
        np.testing.assert_allclose(x, expected[k], rtol=1e-6, equal_nan=True)
        assert report["formulas"][k]["cache_key"] != other["formulas"][k]["cache_key"]
    save(actual, report, plain_dir / "result")
    assert len(list((plain_dir / "result").glob("*.parquet"))) == 7
    with pytest.raises(FileExistsError):
        save(actual, report, plain_dir / "result")


@pytest.mark.parametrize(
    "column,value",
    [
        ("open", 0),
        ("date", "2000-01-01"),
        ("volume", -1),
        ("close", np.inf),
        ("low", 20),
        ("trading", 3),
    ],
)
def test_bad_row(column, value):
    f = make_feed()
    f.bars.loc[0, column] = value
    with pytest.raises(ValueError):
        validate(f)


def test_duplicates_and_bad_symbols():
    f = make_feed()
    f.bars = pd.concat([f.bars, f.bars])
    with pytest.raises(ValueError):
        validate(f)
    f.symbols[0] = "../bad"
    with pytest.raises(ValueError):
        validate(f)


def test_tushare_units_and_cross_check(plain_dir):
    path = plain_dir / "daily.csv"
    path.write_text(
        "ts_code,trade_date,open,high,low,close,vol,amount\n600000.SH,20170103,10,12,9,11,1.23,1.345\n"
    )
    a = feeds.cn_csv(path, "tushare")
    b = feeds.cn_csv(path, "tushare")
    assert a.symbols == ["SH600000"] and str(a.sessions[0].date()) == "2017-01-03"
    assert a.bars.volume.item() == 123 and a.bars.amount.item() == 1345
    b.bars.loc[0, "amount"] += 1
    assert compare(a, b)["fields"]["amount"]["max_abs"] == 1
    b.metadata["basis"] = "forward_adjusted_legacy"
    with pytest.raises(ValueError):
        compare(a, b)


def test_baostock_missing_and_membership(plain_dir):
    (plain_dir / "bars").mkdir()
    spec = {
        "source": "baostock",
        "start": "2020-01-02",
        "end": "2020-01-03",
        "symbols": ["sh.600000"],
        "universe": "explicit",
        "fields": "close",
    }
    (plain_dir / "request.json").write_text(json.dumps(spec))
    (plain_dir / "universe.csv").write_text("code\nsh.600000\n")
    (plain_dir / "calendar.csv").write_text("calendar_date\n2020-01-02\n2020-01-03\n")
    with pytest.raises(FileNotFoundError):
        feeds.baostock(plain_dir)
    (plain_dir / "bars/sh.600000.csv").write_text(
        "code,date,close,adjustflag\nsh.600000,2020-01-03,12,2\n"
    )
    with pytest.raises(ValueError, match="raw"):
        feeds.baostock(plain_dir)
    spec["universe"] = "hs300_at_start"
    (plain_dir / "request.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="dated constituents"):
        feeds.baostock(plain_dir)


def test_alpaca_sip_pagination_and_local_dates(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "sample")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "example")
    calls = []

    class Page:
        def raise_for_status(self):
            pass

        def json(self):
            day = len(calls)
            return {
                "next_page_token": "next" if day == 1 else None,
                "bars": {
                    "AAPL": [
                        {
                            "o": 10,
                            "h": 11,
                            "l": 9,
                            "c": 10,
                            "v": 1000,
                            "vw": 10,
                            "t": f"2025-07-0{day}T04:00:00Z",
                        }
                    ]
                },
            }

    def get(url, **opts):
        assert opts["params"]["feed"] == "sip" and opts["params"]["adjustment"] == "raw"
        assert "APCA-API-SECRET-KEY" in opts["headers"]
        calls.append(opts["params"].get("page_token"))
        return Page()

    monkeypatch.setattr(feeds.requests, "get", get)
    f = feeds.alpaca(["aapl"], "2025-07-01", "2025-07-02")
    assert calls == [None, "next"]
    assert validate(f)[2]["session_range"] == ["2025-07-01", "2025-07-02"]
    assert "example" not in json.dumps(f.metadata)
