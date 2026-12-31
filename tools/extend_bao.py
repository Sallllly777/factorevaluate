"""Explicitly online, resumable, public BaoStock data only. Run from project root."""
import sys
import argparse
import socket
import time
from pathlib import Path

def guard(event, args):
    if event in {"os.link","os.symlink","subprocess.Popen","os.system","os.exec","os.spawn","os.startfile","socket.sendto"}:
        raise PermissionError(event)
    if event in {"socket.getaddrinfo","socket.gethostbyname"} and args[0] != "public-api.baostock.com":
        raise PermissionError(event)
    if event == "socket.connect" and args[1][1] != 10030:
        raise PermissionError(event)

ROOT = Path(".local/bao-2022")
START, END = "2022-01-04", "2025-12-31"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", required=True, action="store_true")
    parser.add_argument("task", nargs="+", choices=["start", "members", "additional", "extra"])
    args = parser.parse_args()
    sys.addaudithook(guard)
    for task in args.task:
        for attempt in range(4):
            try:
                fetch(task)
                break
            except (RuntimeError, OSError) as exc:
                if attempt == 3:
                    raise
                print("Retry", task, exc, flush=True)
                time.sleep(5 * (attempt + 1))


def fetch(task):
    import baostock as bs
    import pandas as pd
    from factor_evolution.data.baostock_feed import collect, _frame, _write
    if task == "start":
        return collect(ROOT, START, END)
    dest = ROOT / "supplement"
    dates = pd.read_csv(ROOT / "calendar.csv").calendar_date
    d = pd.to_datetime(dates)
    if task == "additional":
        from factor_evolution.data.baostock_feed import FIELDS
        import re
        initial = set(pd.read_csv(ROOT / "universe.csv").code)
        folder = dest / "additional" / "bars"
        folder.mkdir(parents=True, exist_ok=True)
        # A second invocation can append new members after more samples arrive.
        seen = set()
        while True:
            files = sorted((dest / "members").glob("*.csv"))
            new = [p for p in files if p not in seen]
            if not new:
                break
            seen.update(new)
            pool = set(pd.concat([pd.read_csv(p) for p in new]).code)
            extra = sorted(pool - initial - {p.stem for p in folder.glob("*.csv")})
            if not extra:
                break
            if not all(re.fullmatch(r"(sh|sz)\.[0-9]{6}", code) for code in extra):
                raise ValueError("Invalid ticker")
            socket.setdefaulttimeout(35)
            login = bs.login()
            if login.error_code != "0":
                raise RuntimeError(login.error_msg)
            try:
                for code in extra:
                    bars = _frame(bs.query_history_k_data_plus(code, FIELDS, start_date=START,
                                  end_date=END, frequency="d", adjustflag="3"))
                    if bars.empty or not bars.code.eq(code).all():
                        raise ValueError("Missing " + code)
                    _write(bars, folder / (code + ".csv"))
                    print(code, len(bars), flush=True)
                    time.sleep(.25)
            finally:
                bs.logout()
        return
    socket.setdefaulttimeout(100 if task == "extra" else 35)
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(login.error_msg)
    def save(group, key, query):
        folder = dest / group
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (key + ".csv")
        if path.exists():
            if group != "industry":
                return
            old = pd.read_csv(path)
            if len(old) > 4000 and old.code.str.startswith("sz.").any() and not old.code.duplicated().any():
                return
        frame = _frame(query())
        if group == "industry":
            if (len(frame) <= 4000 or not frame.code.str.startswith("sz.").any()
                    or frame.code.duplicated().any() or frame.updateDate.max() > key):
                raise RuntimeError("Incomplete industry query " + key)
            if path.exists():
                # Preserve an incomplete response for inspection before replacing the cache.
                from shutil import copyfile
                backup = path.with_suffix(".partial")
                if not backup.exists():
                    copyfile(path, backup)
        if frame.empty:
            raise ValueError("Empty " + key)
        if group == "members" and (frame.code.duplicated().any() or frame.updateDate.max() > key):
            raise ValueError("Invalid member list")
        _write(frame, path)
        time.sleep(.23)
    try:
        if task == "members":
            save("index", "sh.000300", lambda: bs.query_history_k_data_plus("sh.000300",
                 "date,code,open,high,low,close,preclose,volume,amount", start_date=START, end_date=END, frequency="d", adjustflag="3"))
            # Walk back one session before each supplier update. Avoid repeatedly
            # requesting unchanged weeks and capture temporary changes as well.
            day = END
            while True:
                save("members", day, lambda: bs.query_hs300_stocks(date=day))
                snapshot = pd.read_csv(dest / "members" / (day + ".csv"))
                versions = snapshot.updateDate.unique()
                if len(versions) != 1 or not versions[0] <= day:
                    raise ValueError("Ambiguous update date")
                print(day, versions[0], len(snapshot), flush=True)
                earlier = dates[dates < versions[0]]
                if earlier.empty:
                    break
                day = earlier.iloc[-1]
        elif task == "extra":
            for day in sorted({START, *dates.groupby(d.dt.to_period("M")).last()}):
                save("industry", day, lambda: bs.query_stock_industry(date=day))
    finally:
        bs.logout()

if __name__ == "__main__":
    main()
