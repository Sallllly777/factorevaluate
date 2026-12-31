"""The default CLI must not request data, even when an input is missing."""
import sys

import pandas as pd
import pytest

from factor_evolution import cli
from factor_evolution.data.alpaca_export import alpaca_export
from factor_evolution.data.schema import validate

DATES = ["--start", "2025-01-02", "--end", "2025-07-02"]
NAMES = ["--symbols", "AAPL"]


@pytest.mark.parametrize(
    "args",
    [
        ["us-sample"],
        ["us-archive", *DATES, *NAMES],
        ["yahoo", *DATES, *NAMES],
        ["alpaca", *DATES, *NAMES],
        ["bao", "missing", *DATES],
    ],
)
def test_block_missing_cache(plain_dir, monkeypatch, args):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected provider connection")

    monkeypatch.chdir(plain_dir)
    monkeypatch.setattr(cli, "collect", forbidden)
    monkeypatch.setattr(cli.feeds, "yahoo", forbidden)
    monkeypatch.setattr(cli.feeds, "alpaca", forbidden)
    monkeypatch.setattr("requests.sessions.Session.request", forbidden)
    monkeypatch.setattr(sys, "argv", ["factor-lab", *args])
    with pytest.raises((ValueError, FileNotFoundError)):
        cli.main()


def test_alpaca_export(plain_dir):
    file = plain_dir / "bars.csv"
    file.write_text(
        "symbol,timestamp,open,high,low,close,volume,trade_count,vwap\n"
        "AAPL,2025-01-02T05:00:00Z,10,13,9,12,333,25,11\n"
        "AAPL,2025-07-02T04:00:00Z,12,14,11,12,444,31,12\n"
    )
    params = {"feed": "sip", "adjustment": "raw", "timeframe": "1Day"}
    feed = alpaca_export(file, **params)
    assert validate(feed)[2]["session_range"] == ["2025-01-02", "2025-07-02"]
    assert feed.bars.date.dt.tz is None
    assert feed.bars.date.iloc[-1] == pd.Timestamp("2025-07-02")
    with pytest.raises(ValueError):
        alpaca_export(file, **{**params, "feed": "iex"})
    with pytest.raises(ValueError):
        alpaca_export(file, **{**params, "adjustment": "split"})
    file.write_text(file.read_text().replace("04:00:00Z", "04:00:00"))
    with pytest.raises(ValueError):
        alpaca_export(file, **params)
