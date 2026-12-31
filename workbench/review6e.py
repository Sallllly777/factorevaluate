"""Independent accounting from frozen public results. Does not select any candidates."""
import csv, math, random, json, hashlib
from statistics import mean
from pathlib import Path
from .replay import ROOT, check

BASE=ROOT/"reports/research6"
LOCK="cf0e6f50e20cb2bc340c14b3dcbf6022a6e6befee4b4f592e7dc4dcd2083a2ac"
ARMS=("R","RM","L","LM")
def near(x,y):
    check(math.isclose(float(x),float(y),abs_tol=1e-6),f"Mismatch {x} vs {y}")

def interval(series,block):
    n=len(series)
    rand=random.Random(62026+block)
    totals=[]
    for _ in range(5000):
        t=0.
        for i in range(0,n,block):
            j=rand.randrange(n)
            t+=sum(series[(j+u)%n] for u in range(min(block,n-i)))
        totals.append(t)
    totals.sort()
    return [round(totals[k],2) for k in [124,4874]]

def verify():
    buf=(BASE/"study62.json").read_bytes()
    check(hashlib.sha256(buf).hexdigest()==LOCK,"changed 6D.2 evidence")
    obj=json.loads(buf)
    cases=obj["cases"]
    with (BASE/"study62.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    idx={(r["arm"],r["seed"]):r for r in rows}
    check(len(rows)==len(idx)==144 and len(cases)==36,"scope")
    sums=obj["results"]
    out={}
    for a in ARMS:
        pnl=[];receipts=[];fees=[];wins=[];errors=[]
        for seed,book in cases.items():
            r=book[a];row=idx[a,seed]
            check(r["config"]==dict(seed=seed,memory=a.endswith("M"),depth=3,fee=5,hold=5,goal="net"),"design")
            check(len(r["nodes"])==7 and len(r["rounds"])==3,"seats")
            for g in r["rounds"]:
                check(len(g["slate"])==2 and all(a.endswith("M") and m["p"].startswith("24") for m in g["memory"]),"history")
                if g["receipt"]:receipts.append(g["receipt"])
            check(r["nodes"][0]["train"]["end"]<r["control"]["start"]<r["control"]["end"]<r["test"]["summary"]["start"],"time")
            best=max(r["nodes"][1:],key=lambda x:x["train"]["score"])
            check(best["id"]==r["best"]==row["best"],"training winner")
            ch,co=r["challenger"],r["control"]
            accepted=(not best["train"]["empty"] and not ch["empty"] and
                best["train"]["score"]>r["nodes"][0]["train"]["score"] and
                ch["net"]>co["net"] and ch["dd"]<=1.2*co["dd"] and ch["risk"]<=co["risk"]+.15)
            check(accepted==r["accepted"]==(row["accepted"]=="True") and
                  r["choice"]==row["choice"]==(r["best"] if accepted else seed),"review")
            sel=r["test"] if accepted else r["baseline"]
            pnl.append([x["net"] for x in sel["days"]])
            check(len(pnl[-1])==82,"window")
            base=r["baseline"]["summary"]["net"]
            delta=sum(pnl[-1])-base if accepted else 0
            for k,x in dict(net=sum(pnl[-1]),base=base,delta=delta,fees=sel["summary"]["fees"],
                            dd=sel["summary"]["dd"],forced=r["test"]["summary"]["net"]-base).items():
                near(row[k],x)
            near(r["delta"],delta)
            if accepted:(wins if delta>0 else errors).append(delta)
            fees.append(sel["summary"]["fees"])
        s=sums[a]
        check(len(receipts)==(108 if a.startswith("L") else 0),"receipts")
        for q in receipts:
            near(q["cost"],(q["hit"]*.02+q["miss"]+4*q["output"])*q["tariff"]/1e6)
        near(sum(q["cost"] for q in receipts),s["cost"])
        net=high=dd=0
        for row,col in zip(s["days"],zip(*pnl),strict=True):
            near(mean(col),row["net"])
            near(row["gross"]-5*row["traded"],row["net"])
            net+=mean(col);high=max(net,high);dd=max(dd,high-net)
        near(net,s["net"]);near(dd,s["dd"]);near(mean(fees),s["fees"])
        check((len(wins),len(errors)+len(wins))==(s["wins"],s["accepted"]),"adoptions")
        out[a]=dict(positive=round(sum(wins)/36,2),negative=round(sum(errors)/36,2),
                    stress=[round(s["gross"]-s["fees"]*i/5,2) for i in [0,5,10,15]])
    for a,b in [("RM","R"),("LM","L"),("L","R"),("LM","RM")]:
        d=[x["net"]-y["net"] for x,y in zip(sums[a]["days"],sums[b]["days"],strict=True)]
        effects=[r[a]["delta"]-r[b]["delta"] for r in cases.values()]
        near(mean(effects),sum(d))
        out[a+"-"+b]=dict(diff=round(sum(d),2),wins=sum(x>1e-6 for x in effects),
                          losses=sum(x< -1e-6 for x in effects),
                          intervals={str(k):interval(d,k) for k in [5,10,20]})
    return out

if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
