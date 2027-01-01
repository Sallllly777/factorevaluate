"""Compact numeric grammar, blind to date, parent, universe and review results."""
import json,random,getpass,hashlib,time,sys,threading,math,re,warnings,argparse
from pathlib import Path
from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/".local/7d"
sys.path.insert(0,str(HERE.parent/"7a"))
from provider7 import balance,ensure,request,encode,band,MODEL
FOLDER=OUT/"calls"
STATUS=OUT/"status.json"
SYSTEM="""Design two novel complementary cross-sectional factors for one anonymous component of a long-only portfolio. Aim for positive incremental net PnL with low downside and redundancy. t shows four trials residualize, smooth5, reverse, blend reversal, in that order. Rows [net gain bp,last20 gain bp,extra drawdown bp,extra fee bp]. s=[market trend,volatility,portfolio excess] normalized. h optional similar-state history in trial order [next gain bp,loss probability]. Generate two distinct mechanisms, use history to avoid failures. d optional parent defects [down-day excess bp,relative beta,relative volatility,holdings overlap,fees bp,mean excess bp]. For a address the worst defect. For b diversify the portfolio with a different hedge or return driver. Return JSON only: keys a,b each an array of five integers [left,operator,right,smoothing,flip]. Select distinct left/right fields 0 parent,1 reversal,2 low volatility,3 liquidity,4 low beta,5 trend20,6 parent change,7 style residual. Operator 0 sum,1 difference,2 product,3 residualize left against right,4 left scaled by one plus half right. Smoothing 0 none,1 short,2 long. Flip 0 normal,1 negate. No prose."""
def jobs(tasks):
    for phase,origins,n,reps in [("p",1,6,1),("d",6,36,5)]:
        group=[]
        for o in range(origins):
            for i in range(n):
                for r in range(reps):
                    for arm in "MN":
                        p=dict(tasks[o][i])
                        if arm=="N":p["d"]=[]
                        group.append((f"{phase}.{o}.{i}.{r}.{arm}",p))
        random.Random(704+len(group)).shuffle(group)
        yield from group

def build(p):
    ensure(set(p)=={"t","s","h","d"})
    for k,width,sizes in [("t",4,[4]),("s",3,[1]),("h",2,[4]),("d",6,[0,1])]:
        rows=[p[k]] if k=="s" or (k=="d" and p[k]) else p[k]
        ensure(type(rows) is list and len(rows) in sizes)
        for row in rows:
            ensure(type(row) is list and len(row)==width and all(type(x) in (int,float)
                   and math.isfinite(x) and abs(x)<10000 and round(x,3)==x for x in row))
    body=dict(model=MODEL,messages=[dict(role="system",content=SYSTEM),dict(role="user",content=encode(p))],
              max_tokens=240,temperature=.75,thinking={"type":"disabled"},response_format={"type":"json_object"})
    ensure(len(encode(body).encode())+96<=2000)
    return body

def digest(p):return hashlib.sha256(encode(build(p)).encode()).hexdigest()

def valid(v):
    return type(v) is list and len(v)==5 and all(type(x) is int and 0<=x<n for x,n in zip(v,[8,5,8,3,2])) and v[0]!=v[2]

def parse(res,p):
    try:
        d=json.loads(res["choices"][0]["message"]["content"])
        if not isinstance(d,dict):return []
        a,b=d["a"],d["b"]
        if valid(a) and valid(b) and a!=b:
            return [a,b]
    except (ValueError,TypeError,IndexError,KeyError):pass
    return []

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
    ensure(len(todo)==len(set(k for k,p in todo))==2172 and 5920*2172<=12860000)
    for k,p in todo: build(p)
    print("Verified all 2172 packets, no private strings.")
    if not online:return
    if all((FOLDER/(k+".json")).exists() for k,p in todo):
        print("Already complete. No network request.")
        return
    ensure(sys.stdin.isatty())
    warnings.simplefilter("error",getpass.GetPassWarning)
    FOLDER.mkdir(exist_ok=True,parents=True)
    update(phase="waiting")
    print("7D | DeepSeek Flash | 12 pilot (min 10) + 2160 | CNY 12.86 max")
    key=getpass.getpass("API key (hidden), then Enter: ").strip()
    try:
        before=balance(key)
    except Exception as exc:
        if str(exc)!="HTTP 401":raise
        update(phase="retry_key")
        key=getpass.getpass("HTTP 401. Verify your key, then re-enter (hidden): ").strip()
        before=balance(key)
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
                if len(counts)%180==0:print(len(counts),"/2172",flush=True)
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
