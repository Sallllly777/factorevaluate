"""Explicit online BaoStock supplements. Keep provider responses separate from price snapshots."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import sys
import time
import re
from extend_bao import guard, ROOT, START, END

OUT = ROOT / "supplement" / "evidence-v1"
PILOT = ("sh.600000", "sz.000001", "sh.600519", "sz.000333")


def jobs(bs, task, codes):
    if task == "basic":
        yield "basic", "all", bs.query_stock_basic, {}
        return
    if task == "legacy":
        for change in json.loads(Path("contracts/symbol_history.json").read_text(encoding="utf8")):
            previous = change["previous"]
            if not re.fullmatch(r"(SH|SZ)[0-9]{6}",previous):
                raise ValueError("Invalid legacy ticker")
            code = previous[:2].lower()+"."+previous[2:]
            yield task,code,bs.query_adjust_factor,dict(code=code,start_date=START,end_date=change["effective"])
        return
    for code in codes:
        if task == "adjust":
            yield task, code, bs.query_adjust_factor, dict(code=code,start_date=START,end_date=END)
        if task == "turn":
            yield task, code, bs.query_history_k_data_plus, dict(code=code,
                fields="date,code,close,volume,turn,tradestatus,adjustflag", start_date=START,
                end_date=END,frequency="d",adjustflag="3")
        if task == "dividend":
            for year in ([2022] if codes == PILOT else range(2022,2026)):
                yield task, f"{code}-{year}", bs.query_dividend_data, dict(code=code,year=year,yearType="operate")
        if task == "profit":
            for year, quarter in ([(2023,4),(2024,1),(2024,2)] if codes == PILOT else
                                   [(y,q) for y in range(2021,2026) for q in range(1,5)]):
                yield task,f"{code}-{year}q{quarter}",bs.query_profit_data,dict(code=code,year=year,quarter=quarter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", required=True, action="store_true")
    ap.add_argument("--union", action="store_true",help="Expand to all archived tickers")
    ap.add_argument("tasks", nargs="+", choices=["basic","adjust","turn","profit","dividend","legacy"])
    args = ap.parse_args()
    sys.addaudithook(guard)
    import baostock as bs
    from factor_evolution.data.baostock_feed import _frame
    codes = PILOT
    if args.union:
        codes = sorted({p.stem for d in [ROOT/"bars",ROOT/"supplement"/"additional"/"bars"]
                        for p in d.glob("*.csv")})
        if len(codes)!=426 or not all(re.fullmatch(r"(sh|sz)\.[0-9]{6}",c) for c in codes):
            raise ValueError("Expected the 426-stock union")
    socket.setdefaulttimeout(75)
    logged = False
    try:
        for task in args.tasks:
            for group,key,call,params in jobs(bs,task,codes):
                dest = OUT/group/(key+".json")
                if dest.exists():
                    cached = json.loads(dest.read_text(encoding="utf8"))
                    if cached["params"] != params or cached["api"] != call.__name__:
                        raise ValueError("Conflicting cached response")
                    continue
                for attempt in range(3):
                    try:
                        if not logged:
                            login=bs.login()
                            if login.error_code!="0":
                                raise RuntimeError(login.error_msg)
                            logged = True
                        frame=_frame(call(**params))
                        if not frame.empty and "code" in params and not frame.code.eq(params["code"]).all():
                            raise ValueError("Unexpected ticker")
                        if group == "basic" and (len(frame)<4000 or frame.code.duplicated().any()):
                            raise RuntimeError("Incomplete security master")
                        if group=="turn" and (frame.empty or not frame.adjustflag.eq("3").all()):
                            raise ValueError("Missing raw quote")
                        break
                    except (RuntimeError,OSError) as exc:
                        if attempt==2:
                            raise
                        print("Retry",group,key,exc, flush=True)
                        if logged:
                            bs.logout()
                        logged = False
                        time.sleep(3*(attempt+1))
                data=dict(api=call.__name__,params=params,retrieved_at=datetime.now(timezone.utc).isoformat(),
                          columns=list(frame),rows=frame.to_dict("records"))
                dest.parent.mkdir(exist_ok=True,parents=True)
                temp = dest.with_suffix(".part")
                temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf8")
                temp.replace(dest)
                print(group,key,len(frame),flush=True)
                time.sleep(.25)
    finally:
        if logged:
            bs.logout()


if __name__=="__main__":
    main()
