"""Compact numeric grammar, blind to date, parent, universe and review results."""
import json,random,getpass,hashlib,time,sys,threading,math,re,warnings,argparse
from pathlib import Path
from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/".local/7e"
sys.path.insert(0,str(HERE.parent/"7a"))
from provider7 import balance,ensure,request,encode,band,MODEL
FOLDER=OUT/"calls"
STATUS=OUT/"status.json"

for name in ("7c","7d"):sys.path.insert(0,str(HERE.parent/name))
import client as c, ask7d as d

def packet(t,arm):
    return dict(t) if arm=="D" else {k:t[k] for k in ("s","t","h")}

def jobs(tasks):
    for phase,origins,n,reps in [("p",[6],6,1),("d",range(4,8),36,5)]:
        group=[(f"{phase}.{o}.{i}.{r}.{a}",packet(tasks[o][i],a))
               for o in origins for i in range(n) for r in range(reps)
               for a in ("AD" if o>=6 else "A")]
        random.Random(705+len(group)).shuffle(group)
        yield from group

def driver(p):return d if "d" in p else c
def build(p):return driver(p).build(p)
def digest(p):return driver(p).digest(p)
def parse(res,p):return driver(p).parse(res,p)

def update(**s):
    tmp=STATUS.with_suffix(".tmp")
    tmp.write_text(encode(s))
    for n in range(6):
        try:
            tmp.replace(STATUS)
            return
        except PermissionError:
            if n==5:raise
            time.sleep(.1*(n+1))

def run(online):
    tasks=json.loads((OUT/"tasks.json").read_bytes())
    todo=list(jobs(tasks))
    ensure(len(todo)==len(set(k for k,p in todo))==1092 and 5920*1092<=6470000)
    for k,p in todo: build(p)
    print("Verified all 1092 packets, no private strings.")
    if not online:return
    if all((FOLDER/(k+".json")).exists() for k,p in todo):
        print("Already complete. No network request.")
        return
    ensure(sys.stdin.isatty())
    warnings.simplefilter("error",getpass.GetPassWarning)
    FOLDER.mkdir(exist_ok=True,parents=True)
    update(phase="waiting")
    print("7E | DeepSeek Flash | 12 pilot (min 10) + 1080 | CNY 6.47 max")
    while True:
        key=getpass.getpass("API key (hidden), then Enter: ").strip()
        if not re.fullmatch(r"[!-~]{12,512}",key):
            update(phase="retry_key",error="format")
            print("Invalid format. Paste the key alone without quotes or spaces, then press Enter.")
            continue
        try:
            before=balance(key)
            break
        except ValueError as exc:
            if str(exc)!="HTTP 401":raise
            update(phase="retry_key",error="HTTP 401")
            print("HTTP 401. Check key and retry.")
    lock=threading.Lock()
    stop=threading.Event()
    counts=[]
    def send(job):
        if stop.is_set():return
        name,p=job
        try:
            dst=FOLDER/(name+".json")
            if dst.exists():
                r=json.loads(dst.read_bytes())
                ensure(r["digest"]==digest(p))
            else:
                with (FOLDER/(name+".intent")).open("x") as f:f.write(digest(p))
                t=time.time()
                result=request(key,build(p))
                done=time.time()
                u=result["usage"]
                h,m,o=[u[k] for k in ["prompt_cache_hit_tokens","prompt_cache_miss_tokens","completion_tokens"]]
                ensure(min(h,m,o)>=0 and h+m==u["prompt_tokens"]<=2000 and o<=240)
                rate=band(result.get("created",t))
                r=dict(digest=digest(p),choice=parse(result,p),hit=h,miss=m,out=o,tariff=rate,
                       model=MODEL,cost=(2*h+100*m+400*o)*rate/1e8,ms=round((done-t)*1000))
                with dst.open("x") as f:f.write(encode(r))
            with lock:
                counts.append(r)
                if len(counts)%12==0:
                    update(phase=name[0],count=len(counts),valid=sum(bool(x["choice"]) for x in counts))
                if len(counts)%180==0:print(len(counts),"/1092",flush=True)
        except Exception:
            stop.set()
            raise
    for group in (todo[:12],todo[12:]):
        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(send,group))
        ensure(sum(bool(r["choice"]) for r in counts[:12])>=10,"pilot failed")
    delta=None
    try:delta=[str(Decimal(x)-Decimal(y)) for x,y in zip(before,balance(key))]
    except Exception:pass
    update(phase="complete",count=len(counts),valid=sum(bool(x["choice"]) for x in counts),
           accrued=sum(x["cost"] for x in counts),session_delta=delta)
    print("Finished.")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--online",action="store_true")
    args=parser.parse_args()
    if not args.online:run(False)
    else:
        try:run(True)
        except Exception as e:
            msg=str(e) if re.fullmatch("HTTP [0-9]{3}|pilot failed",str(e)) else type(e).__name__
            if FOLDER.exists():
                update(phase="stopped",error=msg,receipts=len(list(FOLDER.glob("*.json"))))
            print("Stopped",msg)
            sys.exit(1)
