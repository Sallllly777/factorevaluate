"""Append-only public 2026 panel for the locked 5C.5 evaluation."""

import re
import socket
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(p).resolve()) for p in ("tools", "src")]
import baostock as bs
import pandas as pd
from extend_bao import guard

from factor_evolution.data.baostock_feed import FIELDS, _frame, _write

ROOT = Path(".local/llm_v1/holdout26")
END = "2026-12-25"


def fetch():
    for name in ("bars", "members", "industry"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    socket.setdefaulttimeout(20)
    if bs.login().error_code != "0":
        raise RuntimeError("login")

    def get(name, fn):
        dest = ROOT / (name + ".csv")
        if dest.exists():
            return pd.read_csv(dest)
        result = _frame(fn())
        if result.empty:
            raise RuntimeError(name)
        _write(result, dest)
        time.sleep(0.22)
        return result

    def prices(code):
        return bs.query_history_k_data_plus(
            code, FIELDS + ",turn", start_date="2025-06-01", end_date=END, frequency="d", adjustflag="3"
        )

    try:
        days = get("index", lambda: prices("sh.000300")).date.tolist()
        day = days[-1]
        pool = set()
        while True:
            frame = get("members/" + day, lambda day=day: bs.query_hs300_stocks(date=day))
            version = frame.updateDate.min()
            if len(frame) != 300 or frame.code.nunique() != 300 or frame.updateDate.max() > day:
                raise ValueError(day)
            pool.update(frame.code)
            print(day, version, len(pool), flush=True)
            if version <= "2025-12-31":
                break
            day = max(d for d in days if d < version)
        for i, code in enumerate(sorted(pool, reverse="--reverse" in sys.argv)):
            if not re.fullmatch(r"(sh|sz)\.[0-9]{6}", code):
                raise ValueError(code)
            if "--reverse" in sys.argv and not code.startswith("sz."):
                continue
            x = get("bars/" + code, lambda code=code: prices(code))
            if not x.code.eq(code).all() or x.date.duplicated().any():
                raise ValueError(code)
            if i % 25 == 0:
                print(i, code, len(x), flush=True)
        for d in ["2026-01-05"]:
            z = get("industry/" + d, lambda d=d: bs.query_stock_industry(date=d))
            print(d, len(z), flush=True)
    finally:
        bs.logout()


if __name__ == "__main__":
    if sys.argv[1:] not in (["--online"], ["--online", "--reverse"]):
        raise SystemExit("requires --online")
    sys.addaudithook(guard)
    for i in range(4):
        try:
            fetch()
            break
        except (RuntimeError, OSError) as e:
            if i == 3:
                raise
            print(e, flush=True)
            time.sleep(4)
