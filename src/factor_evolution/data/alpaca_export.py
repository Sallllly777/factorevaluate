"""Read a local CSV export of alpaca-py BarSet.df. No SDK, keys or network needed."""
from pathlib import Path

import pandas as pd

from .feeds import OHLC, _observed


def alpaca_export(path: Path, *, feed: str, adjustment: str, timeframe: str):
    # SDK DataFrames do not preserve these request parameters. Never infer them from the bars.
    if (feed, adjustment, timeframe) != ("sip", "raw", "1Day"):
        raise ValueError("Expected a declared SIP raw daily export")
    if path.suffix.lower() != ".csv" or not path.is_file():
        raise ValueError("Provide an existing CSV file")
    raw = pd.read_csv(path, dtype={"symbol": str, "timestamp": str})
    columns = ["symbol", "timestamp", *OHLC, "volume"]
    if raw.empty or not set(columns).issubset(raw.columns):
        raise ValueError("Missing alpaca-py BarSet fields")
    if "vwap" in raw:
        columns.append("vwap")
    frame = raw[columns].copy()
    stamps = frame.pop("timestamp")
    if not stamps.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$", na=False).all():
        raise ValueError("Use timezone-aware BarSet timestamps")
    local = pd.to_datetime(stamps, utc=True, format="ISO8601").dt.tz_convert("America/New_York")
    if not local.eq(local.dt.normalize()).all():
        raise ValueError("Expected daily bars at New York midnight")
    frame["date"] = local.dt.tz_localize(None)
    frame["symbol"] = frame.symbol.str.upper()
    return _observed(
        frame,
        "alpaca_py_csv",
        "us",
        "unadjusted",
        feed=feed,
        timeframe=timeframe,
        provenance="user-declared request parameters, not verified by SDK export",
    )
