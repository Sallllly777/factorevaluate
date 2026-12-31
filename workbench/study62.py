"""Summarize either the original batch or a deterministic offline replay."""
import csv,json,sys
from pathlib import Path
from statistics import mean,median
from collections import Counter
from hashlib import sha256

root=Path(".local/workbench62")
target=Path("reports/research6")
replay="--replay" in sys.argv
def read(path):return json.loads(path.read_bytes())
def encode(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)
def dd(xs):
    level=peak=drop=0
    for x in xs:
        level+=x
        peak=max(peak,level)
        drop=max(drop,peak-level)
    return drop

def study():
    records={}
    cases={}
    rows=[]
    old={r["seed"]:r for r in csv.DictReader((target/"paired.csv").open(encoding="utf8")) if r["unit"]=="stock"}
    for arm in ["R","RM","L","LM"]:
        llm=arm.startswith("L")
        folder=("replay" if replay else "flash") if llm else "rules"
        trials=[]
        for i in range(36):
            name=str(i)+"."+str(int(arm.endswith("M")))
            r=read(root/folder/(name+".json"))
            c=r["config"]
            seed=c["seed"]
            assert r["unit"]=="stock" and r["agent"]==("flash" if llm else "rule")
            assert c==dict(depth=3,hold=5,goal="net",fee=5,seed=seed,memory=arm.endswith("M"))
            assert len(r["nodes"])==7 and all(len(t["slate"])==2 for t in r["rounds"]) and len(r["rounds"])==3
            assert all(m["p"].startswith("24") and c["memory"] for t in r["rounds"] for m in t["memory"])
            for j,t in enumerate(r["rounds"]):
                if llm and not replay:assert t["receipt"]==read(root/"receipts"/(name+"."+str(j+1)+".json"))
            if not llm:
                assert abs(float(old[seed]["gain_"+("on" if c["memory"] else "off")+"_bp"])-r["delta"])<1e-6
            sel=r["test" if r["accepted"] else "baseline"]
            assert len(sel["days"])==82
            assert abs(sel["summary"]["net"]-r["baseline"]["summary"]["net"]-r["delta"])<1e-6
            assert all(abs(d["gross"]-d["traded"]*5-d["net"])<1e-7 for d in sel["days"])
            rows.append(dict(arm=arm,seed=seed,base=r["baseline"]["summary"]["net"],choice=r["choice"],
                    best=r["best"],accepted=r["accepted"],delta=r["delta"],net=sel["summary"]["net"],
                    fees=sel["summary"]["fees"],dd=sel["summary"]["dd"],
                    forced=r["test"]["summary"]["net"]-r["baseline"]["summary"]["net"]))
            trials.append((r,sel["days"]))
            public={k:r[k] for k in "agent config unit choice best nodes rounds control challenger reasons delta accepted".split()}
            for k in ["test","baseline"]:
                public[k]=dict(summary=r[k]["summary"],days=[{"net":round(d["net"],8)} for d in r[k]["days"]])
            cases.setdefault(seed,{})[arm]=public
        records[arm]=trials
    assert set(cases)==set(old) and all(len(x)==4 for x in cases.values())
    records["base"]=[(r,r["baseline"]["days"]) for r,_ in records["R"]]
    tables={}
    for arm,pairs in records.items():
        days=[]
        for daily in zip(*(d for r,d in pairs)):
            assert len({row["signal"] for row in daily})==1
            days.append({**{k:mean(row[k] for row in daily) for k in ["gross","cost","net","traded"]},
                         "signal":daily[0]["signal"],"valuation":daily[0]["valuation"]})
        net=[d["net"] for d in days]
        entry=tables[arm]=dict(net=sum(net),dd=dd(net),fees=sum(d["cost"] for d in days),
                              gross=sum(d["gross"] for d in days),days=days)
        if arm=="base":continue
        rr=[r for r,d in pairs]
        attempts=[s for r in rr for g in r["rounds"] for s in g["slate"]]
        replies=[g["receipt"] for r in rr for g in r["rounds"] if g["receipt"]]
        adopted=[r for r in rr if r["accepted"]]
        entry.update(accepted=len(adopted),wins=sum(r["delta"]>0 for r in rr),absolute=sum(r["test"]["summary"]["net"]>0 for r in adopted),
                     loss=sum(min(r["delta"],0) for r in rr)/36,mean=mean(r["delta"] for r in rr),median=median(r["delta"] for r in rr),
                     missed=sum(not r["accepted"] and r["test"]["summary"]["net"]>r["baseline"]["summary"]["net"] for r in rr),
                     improve=sum(n["train"]["score"]>r["nodes"][0]["train"]["score"] for r in rr for n in r["nodes"][1:]),
                     distinct=len(set(s.get("formula",s["op"]) for s in attempts if s.get("source")!="fallback")),
                     fallback=sum(s.get("source")=="fallback" for s in attempts),
                     calls=len(replies),**{k:round(sum(q[k] for q in replies),8) for k in ["hit","miss","output","cost","ms"]})
    for k,row in tables.items():
        print(k,encode({a:round(b,6) for a,b in row.items() if a!="days"}))
        assert abs(row.get("mean",0)-(row["net"]-tables["base"]["net"]))<1e-6
    for a,b in [("LM","RM"),("LM","L"),("L","R")]:
        diffs=sorted((round(c[a]["delta"]-c[b]["delta"],5),k) for k,c in cases.items())
        print(a,b,sum(x>0 for x,k in diffs),sum(x<0 for x,k in diffs),diffs[:4],diffs[-4:])
    doc=encode(dict(cases=cases,results=tables)).encode()
    dest=target/"study62.json"
    if replay:
        assert doc==dest.read_bytes()
        print("Exact match",sha256(doc).hexdigest())
    else:
        dest.write_bytes(doc)
        with (target/"study62.csv").open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
if __name__=="__main__":study()
