"""Collect raw daily bars on an explicit calendar. No login on import."""

import json
import socket
import time
from datetime import date
from pathlib import Path

FIELDS = "date,code,open,high,low,close,preclose,volume,amount,adjustflag,tradestatus,isST"


def _frame(query):
    if query.error_code != "0":
        raise RuntimeError(query.error_msg)
    # SDK get_data uses DataFrame.append for multi-page results (removed in pandas 2).
    import pandas as pd
    records = []
    while query.error_code == "0" and query.next():
        records.append(query.get_row_data())
    # Some SDK versions return False with error_code still "0" if the next
    # page timed out. A full last buffer is not proof of a clean end.
    from baostock.common.contants import BAOSTOCK_PER_PAGE_COUNT
    if len(getattr(query, "data", ())) == BAOSTOCK_PER_PAGE_COUNT:
        raise RuntimeError("Unconfirmed end of BaoStock pagination")
    frame = pd.DataFrame.from_records(records, columns=query.fields)
    if query.error_code != "0":
        raise RuntimeError(query.error_msg)
    return frame


def _write(frame, path):
    temp = path.with_suffix(".part")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def collect(directory: Path, start: str, end: str, symbols=()):
    for attempt in range(4):
        try:
            return _collect(directory, start, end, symbols)
        except (RuntimeError, OSError, ConnectionError) as exc:
            if attempt == 3:
                raise
            print(f"Reconnecting to BaoStock after {exc}", flush=True)
            time.sleep(2**attempt)


def _collect(directory: Path, start: str, end: str, symbols=()):
    """Resume only the same request. Omitting symbols freezes HS300 at start."""
    import re

    import baostock as bs
    import pandas as pd

    if date.fromisoformat(end) < date.fromisoformat(start):
        raise ValueError("end before start")
    symbols = sorted({s.lower() for s in symbols})
    dest = directory / "bars"
    dest.mkdir(parents=True, exist_ok=True)
    spec = {
        "source": "baostock",
        "start": start,
        "end": end,
        "symbols": symbols,
        "universe": "explicit" if symbols else "hs300_at_start",
        "fields": FIELDS,
    }
    job = directory / "request.json"
    if job.exists() and json.loads(job.read_text()) != spec:
        raise ValueError("Choose an empty directory for a different request")
    if not job.exists():
        if any(dest.iterdir()):
            raise ValueError("Unidentified existing files")
        job.write_text(json.dumps(spec, indent=2))
    timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(35)
    logged_in = False
    try:
        login = bs.login()
        if login.error_code != "0":
            raise RuntimeError(login.error_msg)
        logged_in = True
        cal = directory / "calendar.csv"
        if not cal.exists():
            days = _frame(bs.query_trade_dates(start_date=start, end_date=end))
            days = days.loc[days.is_trading_day.astype(str) == "1", ["calendar_date"]]
            if days.empty:
                raise ValueError("Empty trading calendar")
            _write(days, cal)
        uni = directory / "universe.csv"
        if not uni.exists():
            stocks = (
                pd.DataFrame({"code": symbols})
                if symbols
                else _frame(bs.query_hs300_stocks(date=start))
            )
            if stocks.empty or stocks.code.duplicated().any():
                raise ValueError("Invalid universe")
            if not symbols and pd.to_datetime(stocks.updateDate).max() > pd.Timestamp(start):
                raise ValueError("Future constituents")
            _write(stocks, uni)
        pool = pd.read_csv(uni).code.tolist()
        print("Universe:", len(pool), flush=True)
        for i, code in enumerate(pool, 1):
            if not re.fullmatch(r"(sh|sz|bj)\.[0-9]{6}", code):
                raise ValueError(f"Invalid ticker {code}")
            path = dest / (code + ".csv")
            if path.exists():
                continue
            frame = _frame(
                bs.query_history_k_data_plus(
                    code, FIELDS, start_date=start, end_date=end, frequency="d", adjustflag="3"
                )
            )
            if frame.empty or not frame.code.eq(code).all():
                raise ValueError(f"No valid bars for {code}")
            _write(frame, path)
            if i == 1 or i % 20 == 0:
                print("Collected", i, code, len(frame), flush=True)
            time.sleep(0.2)
    finally:
        if logged_in:
            bs.logout()
        socket.setdefaulttimeout(timeout)
