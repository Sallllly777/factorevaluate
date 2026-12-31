"""Explicit public BaoStock only, append-only files, no secrets."""

import re
import socket
import sys
import time
from pathlib import Path

sys.path[:0] = ["tools", "src"]
import baostock as bs
import pandas as pd
from extend_bao import guard

from factor_evolution.data.baostock_feed import FIELDS, _frame, _write

ROOT = Path(".local/recovery_v1/csi500")
END = "2026-11-30"


def get(name, fn):
    path = ROOT / (name + ".csv")
    if not path.exists():
        x = _frame(fn())
        if x.empty:
            raise RuntimeError(name)
        _write(x, path)
        time.sleep(0.19)
    return pd.read_csv(path)


def collect():
    for k in ["members", "bars"]:
        (ROOT / k).mkdir(exist_ok=True, parents=True)

    def prices(code):
        return bs.query_history_k_data_plus(
            code, FIELDS + ",turn", start_date="2023-01-01", end_date=END, frequency="d", adjustflag="3"
        )

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(("login", login.error_code, login.error_msg))
    try:
        index = get("index", lambda: prices("sh.000905"))
        day = index.date.max()
        pool = set()
        while True:
            part = get("members/" + day, lambda day=day: bs.query_zz500_stocks(date=day))
            if (
                part.code.nunique() != 500
                or part.updateDate.nunique() != 1
                or part.updateDate.max() > day
            ):
                raise ValueError(day)
            pool.update(part.code)
            stamp = part.updateDate.min()
            if stamp <= "2025-01-02":
                break
            day = index.loc[index.date < stamp, "date"].max()
        print("pool", len(pool), flush=True)
        codes = sorted(pool)
        for i, code in enumerate(codes):
            if not re.fullmatch(r"(sh|sz)\.[0-9]{6}", code):
                raise ValueError(code)
            df = get("bars/" + code, lambda code=code: prices(code))
            if not df.code.eq(code).all() or df.date.duplicated().any():
                raise ValueError(code)
            if i % 40 == 0:
                print(i, flush=True)
    finally:
        bs.logout()


if __name__ == "__main__":
    if sys.argv[1:] != ["--online"]:
        raise SystemExit("explicit --online only")
    sys.addaudithook(guard)
    socket.setdefaulttimeout(20)
    collect()
