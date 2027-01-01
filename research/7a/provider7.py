"""One fixed, bounded 7A pilot and screen. Never put a key in a file or argv."""
import argparse, getpass, hashlib, json, math, sys, threading, time, warnings
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from screen import OUT, ROOT, jobs

sys.path.insert(0,str(ROOT/"workbench"))
from provider62 import ensure, encode, request, MODEL, band as weekday_band, balance, ZONE
from datetime import datetime


def band(t):
    if datetime.fromtimestamp(t,ZONE).date().isoformat()=="2027-01-01":
        return 1
    return weekday_band(t)

SYSTEM="""Select two unseen experiments to improve net returns after costs and control risk. JSON only, keys a,b distinct integer zero-based row indices in p, reason integer 0-5 for primary defect. d and reason: 0 exposure 1 turnover 2 weak 3 decay 4 drawdown 5 healthy. t rows: original then four tried edits, columns operation,daily net bp,recent daily net,drawdown bp,style risk,turnover,objective (higher better). p rows [starting t row,operation]. Ops -1 original,0 style residual,1 half residual,2 smooth5,3 smooth15,4 reverse,5 innovation,6 blend short reversal,7 liquidity tilt,8 smooth5 then residual. h settled historical rows [op,daily gain,turn change,risk change]. Use failures to avoid redundant edits. Seek one stable improvement and one complementary mechanism. Do not return explanations."""
FOLDER=OUT/"calls"
STATUS=OUT/"status.json"
lock=threading.Lock()
stop=threading.Event()

def build(p):
    ensure(set(p)=={"d","t","p","h"} and type(p["d"]) is int and p["d"] in range(6))
    for k,width,lo,hi in [("t",7,5,5),("h",4,0,4),("p",2,2,16)]:
        ensure(isinstance(p[k],list) and lo<=len(p[k])<=hi)
        for row in p[k]:
            ensure(type(row) is list and len(row)==width)
            ensure(all(type(v) in (int,float) and math.isfinite(v) and abs(v)<100000 and round(v,3)==v for v in row))
            ensure(type(row[0]) is int and row[0] in range(-1,9))
            if k=="p":
                ensure(row[0] in range(5) and type(row[1]) is int and row[1] in range(9))
    body=dict(model=MODEL,temperature=.45,max_tokens=256,thinking={"type":"disabled"},
              messages=[dict(role="system",content=SYSTEM),dict(role="user",content=encode(p))],
              response_format={"type":"json_object"})
    ensure(len(encode(body).encode())+96<=2400,"input cap")
    return body

def parse(result,n):
    try:
        a=json.loads(result["choices"][0]["message"]["content"])
        if (type(a) is dict and all(type(a.get(k)) is int and a[k] in range(n) for k in ("a","b"))
            and a["a"]!=a["b"] and type(a.get("reason")) is int and a["reason"] in range(6)):
            return [a["a"],a["b"],a["reason"]]
    except (ValueError,KeyError,TypeError,IndexError):
        pass
    return []

def digest(p):
    return hashlib.sha256(encode(build(p)).encode()).hexdigest()

def readback(name,p):
    r=json.loads((FOLDER/(name+".json")).read_bytes())
    ensure(r["digest"]==digest(p))
    return r

def update(**state):
    tmp=STATUS.with_suffix(".tmp")
    tmp.write_text(encode(state))
    tmp.replace(STATUS)

def run():
    todo=list(jobs())
    ensure(len(todo)==len({x[0] for x in todo})==576 and 576*6848<3950000)
    for row in todo:
        build(row[-1])
    print("All 576 requests validated. No credentials in requests.")
    if not args.online:
        return
    ensure(sys.stdin.isatty())
    FOLDER.mkdir(exist_ok=True,parents=True)
    warnings.simplefilter("error",getpass.GetPassWarning)
    update(phase="waiting")
    print("7A | DeepSeek Flash | 36 pilot + 540 if valid >=95% | CNY 3.95 max")
    key=getpass.getpass("API key (hidden), then Enter: ").strip()
    before=balance(key)
    total=[]
    def send(job):
        name,_,_,_,p=job
        if stop.is_set():
            return
        try:
            dst=FOLDER/(name+".json")
            if dst.exists():
                receipt=readback(name,p)
            else:
                # Exclusive intent before network. No retries after ambiguous failure.
                with (FOLDER/(name+".intent")).open("x") as f:
                    f.write(digest(p))
                start=time.time()
                res=request(key,build(p))
                finish=time.time()
                u=res["usage"]
                h,m,o=[u[k] for k in ("prompt_cache_hit_tokens","prompt_cache_miss_tokens","completion_tokens")]
                ensure(min(h,m,o)>=0 and h+m==u["prompt_tokens"]<=2400 and o<=256)
                rate=band(res.get("created",start))
                receipt=dict(digest=digest(p),choice=parse(res,len(p["p"])),hit=h,miss=m,out=o,
                             model=MODEL,tariff=rate,cost=(2*h+100*m+400*o)*rate/1e8,
                             seconds=round(finish-start,3),boundary=band(start)!=band(finish))
                with dst.open("x") as f:
                    f.write(encode(receipt))
            with lock:
                total.append(receipt)
                valid=sum(bool(r["choice"]) for r in total)
                update(phase=name.split(".")[0],count=len(total),valid=valid)
                if len(total)%24==0:print(len(total),"valid",valid,flush=True)
        except Exception:
            stop.set()
            raise
    for stage in [todo[:36],todo[36:]]:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(send,stage))
        if len(total)==36:
            ensure(sum(bool(r["choice"]) for r in total)>=35,"pilot failed")
    delta=None
    try:
        delta=[str(Decimal(x)-Decimal(y)) for x,y in zip(before,balance(key))]
    except Exception:
        pass
    update(phase="complete",count=len(total),valid=sum(bool(r["choice"]) for r in total),
           accrued=sum(r["cost"] for r in total),session_delta=delta)
    print("Finished. Key discarded on exit.")
if __name__=="__main__":
    import re
    parser=argparse.ArgumentParser()
    parser.add_argument("--online",action="store_true")
    args=parser.parse_args()
    try:
        run()
    except Exception as exc:
        msg=str(exc) if re.fullmatch(r"HTTP \d{3}|pilot failed",str(exc)) else type(exc).__name__
        if args.online:
            update(phase="stopped",error=msg,receipts=len(list(FOLDER.glob("*.json"))))
        print("Stopped",msg)
        sys.exit(1)
