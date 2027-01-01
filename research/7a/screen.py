"""Make paired, blinded menus entirely from the training segment."""
import hashlib
import json
import random
from pathlib import Path

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
OUT = ROOT / ".local/7a"
OPS = "neutral attenuate decay5 decay15 reverse innovation contrarian liquid joint".split()
ISSUES = "exposure turnover weak decay drawdown healthy".split()
PILOT = "AMT5_60 CN02 CORD20 GAP LOWBETA MOM60_5".split()

def menu(book):
    nodes = book["nodes"][:5]
    z = max(range(1,5),key=lambda i:nodes[i]["train"]["score"])
    paths = [tuple(OPS.index(k) for k in n["id"].split("/")[1:]) for n in nodes]
    seen = set(paths)
    options = []
    for start in (0,z):
        for op in (0,1,4,5,2,3,6,8):
            p = paths[start]
            path = p+((2,0) if op==8 else (op,))
            if path in seen or (p and (p[-1]==op==4 or p[-1]==op==0)):
                continue
            seen.add(path)
            options.append([start,op])
    return options

def history(book):
    # Keep same-defect records with at least two different actions.
    issue=book["rounds"][0]["issue"]
    rows=[r for r in book["rounds"][0]["memory"] if r["issue"]==issue and r["p"].startswith("24")]
    # Backfill from same-defect archived cases when the local match list is sparse.
    rows=rows+list(COHORT.get(issue,[]))
    chosen={}
    for r in rows:
        chosen.setdefault(r["op"],r)
        if len(chosen)==4:
            break
    if len(chosen)<2:
        return []
    return [[OPS.index(r["op"]),round(r["repair"],3),round(r["turn"],3),round(r["risk"],3)] for r in chosen.values()]

def packet(book,arm,pool):
    h=history(book)
    if arm=="S" and h:
        h=[[r[0],*h[(i+1)%len(h)][1:]] for i,r in enumerate(h)]
    if arm=="N":
        h=[]
    train=[]
    for node in book["nodes"][:5]:
        t=node["train"]
        assert t["end"]<"2025-06-11" and t["n"]==100
        op=OPS.index(node["id"].split("/")[-1]) if "/" in node["id"] else -1
        train.append([op,*[round(x,3) for x in (t["net"]/100,t["tail"],t["dd"],t["risk"],t["turn"],t["score"])]])
    return dict(d=ISSUES.index(book["rounds"][0]["issue"]),t=train,h=h,p=pool)

def cohort(books):
    out={}
    for book in books.values():
        for r in book["RM"]["rounds"][0]["memory"]:
            if r["p"].startswith("24"):
                out.setdefault(r["issue"],[]).append(r)
    return out

def jobs():
    for phase,seeds,reps in [("pilot",PILOT,2),("dev",sorted(BOOKS),5)]:
        stage=[]
        for i,seed in enumerate(seeds):
            b=BOOKS[seed]["RM"]
            for rep in range(reps):
                pool=menu(b)
                random.Random(f"7A:{phase}:{seed}:{rep}").shuffle(pool)
                for arm in ("M","N","S"):
                    stage.append((f"{phase}.{i}.{rep}.{arm}",seed,rep,arm,packet(b,arm,pool)))
        random.Random(71036).shuffle(stage)
        yield from stage

raw=(ROOT/"reports/research6/study62.json").read_bytes()
assert hashlib.sha256(raw).hexdigest()==json.loads((HOME/"design.json").read_bytes())["evidence_sha256"]
BOOKS=json.loads(raw)["cases"]
COHORT=cohort(BOOKS)
