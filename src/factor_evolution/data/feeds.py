"""Translate provider conventions once, before building an immutable snapshot."""

import json
import os
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

OHLC = ["open", "high", "low", "close"]


@dataclass
class Feed:
    bars: pd.DataFrame
    sessions: pd.DatetimeIndex
    symbols: list[str]
    metadata: dict


def _cn(code):
    code = code.upper()
    if re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", code):
        code = code[-2:] + code[:6]
    elif re.fullmatch(r"(SH|SZ|BJ)\.[0-9]{6}", code):
        code = code.replace(".", "")
    if not re.fullmatch(r"(SH|SZ|BJ)[0-9]{6}", code):
        raise ValueError(f"Unsupported CN symbol {code}")
    return code


def _observed(frame, source, market, basis, **meta):
    rows = frame.copy()
    rows["date"] = pd.to_datetime(rows.date)
    return Feed(
        rows,
        pd.DatetimeIndex(sorted(rows.date.unique())),
        sorted(rows.symbol.unique()),
        dict(
            source=source,
            market=market,
            basis=basis,
            calendar="observed_union",
            universe="explicit",
            **meta,
        ),
    )


def baostock(directory: Path, *, subset: list[str] | None = None) -> Feed:
    """A partial archive may only be used through an explicit selection of source tickers."""
    spec = json.loads((directory / "request.json").read_text())
    days = pd.DatetimeIndex(pd.read_csv(directory / "calendar.csv").calendar_date)
    stocks = pd.read_csv(directory / "universe.csv")
    if spec["source"] != "baostock" or stocks.empty or stocks.code.duplicated().any():
        raise ValueError("Invalid BaoStock request")
    if spec["universe"] == "hs300_at_start":
        if (
            len(stocks) != 300
            or stocks.updateDate.isna().any()
            or stocks.updateDate.max() > spec["start"]
        ):
            raise ValueError("Invalid dated constituents")
        spec["membership_reported"] = sorted(stocks.updateDate.unique())
    elif sorted(stocks.code) != sorted(spec["symbols"]):
        raise ValueError("Universe does not match request")
    if days.min() < pd.Timestamp(spec["start"]) or days.max() > pd.Timestamp(spec["end"]):
        raise ValueError("Calendar outside requested range")
    spec.pop("symbols")
    spec.pop("fields")
    if subset is not None:
        members = set(stocks.code)
        if not subset or len(set(subset)) != len(subset) or not set(subset) <= members:
            raise ValueError("Expected unique tickers from the original request")
        spec["parent_universe"] = spec["universe"]
        spec["parent_count"] = len(members)
        spec["universe"] = "explicit_subset"
        spec["excluded_codes"] = sorted(members - set(subset))
        stocks = stocks[stocks.code.isin(subset)]
    chunks = []
    for code in stocks.code:
        symbol = _cn(code)
        raw = pd.read_csv(directory / "bars" / f"{code}.csv")
        if raw.empty or not raw.code.eq(code).all() or not raw.adjustflag.eq(3).all():
            raise ValueError(f"Expected raw prices for {code}")
        chunks.append(raw.assign(symbol=symbol).drop(columns=["code", "adjustflag"]))
    bars = pd.concat(chunks, ignore_index=True).rename(
        columns={"isST": "is_st", "tradestatus": "trading"}
    )
    return Feed(
        bars,
        days,
        [_cn(x) for x in stocks.code],
        {**spec, "market": "cn", "basis": "unadjusted", "calendar": "baostock_trade_dates"},
    )


def cn_csv(path: Path, source: str) -> Feed:
    """Two project exports, or native Tushare pro.daily. Never infer price basis."""
    raw = pd.read_csv(path)
    if source == "tushare":
        raw = raw.rename(
            columns={
                "trade_date": "date",
                "datetime": "date",
                "ts_code": "symbol",
                "vol": "volume",
                "turnover": "amount",
                "pre_close": "preclose",
            }
        )
        if "date" in raw:
            raw["date"] = pd.to_datetime(raw.date.astype(str))
        raw["volume"] = raw.volume * 100
        raw["amount"] = raw.amount * 1000
        basis = "unadjusted"
    elif source == "legacy-bao-qfq":
        raw = raw.rename(columns={"datetime": "date", "turnover": "amount"})
        basis = "forward_adjusted_legacy"
    else:
        raise ValueError("Unknown CN source")
    raw["symbol"] = raw.symbol.map(_cn)
    keep = ["date", "symbol", *OHLC, "volume", "amount"]
    if "preclose" in raw:
        keep.append("preclose")
    return _observed(raw[keep], source, "cn", basis)


def _us_request(symbols, start, end):
    names = sorted({x.upper() for x in symbols})
    if not names or any(not re.fullmatch(r"[A-Z][A-Z0-9-]{0,13}", x) for x in names):
        raise ValueError("Expected US equity symbols")
    stop = date.fromisoformat(end) + timedelta(days=1)
    if stop <= date.fromisoformat(start):
        raise ValueError("Empty US range")
    return names, stop.isoformat()


def yahoo(symbols, start, end, cache: Path) -> Feed:
    """Personal research only. Yahoo historical close may already be split-adjusted."""
    import yfinance as yf

    names, stop = _us_request(symbols, start, end)
    yf.set_tz_cache_location(str(cache))
    chunks = []
    for s in names:
        frame = yf.Ticker(s).history(
            start=start,
            end=stop,
            interval="1d",
            auto_adjust=False,
            actions=True,
            repair=False,
            raise_errors=True,
        )
        if frame.empty:
            raise ValueError(f"Missing Yahoo history for {s}")
        frame = frame.rename(columns=lambda c: c.lower().replace(" ", "_"))
        frame["date"] = frame.index.tz_convert("America/New_York").tz_localize(None).normalize()
        chunks.append(
            frame[["date", *OHLC, "volume", "adj_close", "dividends", "stock_splits"]].assign(symbol=s)
        )
    return _observed(
        pd.concat(chunks, ignore_index=True),
        "yahoo",
        "us",
        "vendor_split_history",
        start=start,
        end=end,
        client=yf.__version__,
    )


def alpaca(symbols, start, end) -> Feed:
    """Historical consolidated feed only. No fallback to single exchange quotes."""
    names, stop = _us_request(symbols, start, end)
    keys = ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY")
    if not all(os.environ.get(k) for k in keys):
        raise ValueError("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY for SIP")
    headers = {k.replace("_", "-"): os.environ[k] for k in keys}
    params = {
        "symbols": ",".join(names),
        "timeframe": "1Day",
        "feed": "sip",
        "adjustment": "raw",
        "start": pd.Timestamp(start,tz="America/New_York").isoformat(),
        "end": pd.Timestamp(stop,tz="America/New_York").isoformat(),
        "limit": 10000,
    }
    rows = []
    seen = set()
    while True:
        response = requests.get(
            "https://data.alpaca.markets/v2/stocks/bars",
            headers=headers,
            params=params,
            timeout=45,
            allow_redirects=False,
        )
        response.raise_for_status()
        data = response.json()
        for symbol, bars in data["bars"].items():
            for b in bars:
                day = pd.Timestamp(b["t"]).tz_convert("America/New_York").date().isoformat()
                if start <= day <= end:
                    rows.append([symbol, day, b["o"], b["h"], b["l"], b["c"], b["v"], b["vw"]])
        token = data.get("next_page_token")
        if not token:
            break
        if token in seen:
            raise ValueError("Repeating page token")
        params["page_token"] = token
        seen.add(token)
    frame = pd.DataFrame(rows, columns=["symbol", "date", *OHLC, "volume", "vwap"])
    if sorted(frame.symbol.unique()) != names:
        raise ValueError("Missing or unexpected symbols from SIP")
    return _observed(frame, "alpaca_sip", "us", "unadjusted", start=start, end=end)
