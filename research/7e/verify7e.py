"""Recompute the public experiment from anonymous receipts and daily paths."""
from base7e import *
from select7e import route,gate,approved
from genes import canonical
from api7e import packet,digest,jobs,d
from allocation7e import allocate
from risk7d import plan
from report7 import interval
from statistics import mean

MODES=("normal","stress")
KINDS={"main":(None,3),"fast":(None,1),"fixed":(.2,3),"full":(1.,3),"cash":(None,3)}
def stats(arms,a,m,k="main"):
    h=arms["H"]
    v=arms[a]
    x=[t[k][m] for t in h]
    b=[t[k][m] for t in v]
    delta=[i["net"]-j["net"] for i,j in zip(x,b)]
    def avg(f):return mean(q[f] for q in b)
    result=dict(net=avg("net"),fees=avg("fees"),dd=avg("dd"),res=avg("residual"),diff=mean(delta),
        wins=sum(q>0 for q in delta),positive=sum(q["net"]>0 for q in b),fills=avg("fills"),
        api=mean(q["api"] for q in v),traded=avg("traded"))
    if a!="H" and k=="main":
        result["ci"]=interval([t["daily"] for t in x],[t["daily"] for t in b],
             np.array([p["api"]-q["api"] for p,q in zip(h,v)]),10)
    return result

def summary(z):
    result={}
    for y,t in z["years"].items():
        arms=t["arms"]
        result[y]={m:{a:stats(arms,a,m) for a in arms} for m in MODES}
    return result

def stable(table):
    return all(table[y][m]["H"]["net"]>0 and all(table[y][m][a]["wins"]>=4 and
        table[y][m][a]["diff"]>0 for a in "ERF") for y in ("2025","2026") for m in MODES)

def check_calls(z):
    tasks=z["tasks"]
    new=dict(jobs(tasks))
    expected={f"d.{o}.{i}.{r}.{a}" for o in range(8) for i in range(36) for r in range(5) for a in "AD"}
    assert len(new)==1092 and set(z["calls"])==expected|set(new)
    for key,c in z["calls"].items():
        phase,o,i,r,a=key.split(".")
        p=packet(tasks[int(o)][int(i)],a)
        assert c["digest"]==digest(p)
        v=c["choice"]
        assert not v or (len(v)==(3 if a=="A" else 2) and d.valid(v[0]) and d.valid(v[1]) and v[0]!=v[1] and (a=="D" or v[2] in range(5)))
        h,m,b=c["hit"],c["miss"],c["out"]
        assert min(h,m,b)>=0 and h+m<=2000 and b<=240 and c["tariff"] in (1,2)
        assert abs(c["cost"]-(2*h+100*m+400*b)*c["tariff"]/1e8)<1e-10
    assert sum(bool(z["calls"][k]["choice"]) for k in new if k.startswith("p"))>=10
    cost=sum(z["calls"][k]["cost"] for k in new)
    assert cost<=6.47
    return round(cost,8),sum(bool(z["calls"][k]["choice"]) for k in new)

def check_path(t,api,n):
    assert len(t["daily"])==n and abs(sum(t["daily"])-t["pnl"])<1e-5
    assert abs(t["pnl"]-api-t.get("net",t["pnl"]))<1e-5
    nav=CAP+np.r_[0,np.cumsum(t["daily"])]
    assert abs((1-nav/np.maximum.accumulate(nav)).max()*1e4-t["dd"])<1e-5
    assert min(t["fees"],t["traded"],t["residual"])>=0

def check(z):
    cost,valid=check_calls(z)
    assert len(z["decisions"])==len(z["extra_decisions"])==len(z["tasks"])==8
    for o,dec in enumerate(z["decisions"]):
        tasks=z["tasks"][o]
        half=sorted(range(36),key=lambda i:tasks[i]["d"][0])[:18]
        for a,runs in {**dec,**z["extra_decisions"][o]}.items():
            assert len(runs)==5
            for r,t in enumerate(runs):
                f=t["forecast"]
                assert f["se"]>=0 and f["cap"]==(0 if f["edge"]<=0 else .4 if f["edge"]>f["se"] else .2)
                if a in "BEF":continue
                w=np.array(t["weights"])
                assert len(t["rows"])==len(w)==36 and abs(w.sum()-1)<1e-6 and w.max()<=.050001
                assert w.min()>=.004999 and abs(w-1/36).sum()<=.450001
                fee=0
                for i,row in enumerate(t["rows"]):
                    source=route(tasks[i]) if a=="H" else ("D" if i in half else "A") if a=="J" else a
                    assert row["source"]==source
                    pair=row["pair"]
                    assert len(pair)==2 and all(d.valid(g) for g in pair) and pair[0]!=pair[1]
                    if source in "AD":
                        c=z["calls"][f"d.{o}.{i}.{r}.{source}"]
                        fee+=c["cost"]
                        assert all(canonical(g) in [canonical(v) for v in c["choice"][:2]] for g in pair[:row["direct"]])
                    assert len(row["scores"])==6 and row["op"]==([0,1,2,3]+pair)[int(np.argmax(row["scores"]))]
                    assert row["old"]==approved(max(row["scores"]),row["review"])
                    assert (row["take"],row["abstain"])==gate(row["old"],row["p"],t["quality"])
                assert abs(fee-t["api"])<1e-10
    assert set(z["years"])==set(YEARS)
    for y,v in z["years"].items():
        n=len(v["days"])-2
        assert v["origins"]==YEARS[y] and set(v["arms"])==set("ADHRUBE"+("F" if int(y)>=2025 else ""))
        for a,runs in {**v["arms"],**z["extra"][y]}.items():
            if a=="passive":
                for m in MODES:check_path(runs[m],0,n)
                continue
            assert len(runs)==5
            for r,t in enumerate(runs):
                dec=z["extra_decisions"] if a=="J" else z["decisions"]
                arm="H" if a in ("undo","remove") else a
                assert abs(sum(dec[o][arm][r]["api"] for o in YEARS[y])-t["api"])<1e-9
                assert t["caps"]==[dec[o][arm][r]["forecast"]["cap"] for o in YEARS[y] for _ in range(*WINDOWS[o][2][1:],5)]
                if a in ("undo","remove"):assert t["raw"]==v["arms"]["H"][r]["raw"]
                else:assert plan(t["active"],v["bench"],v["safe"]).tolist()==t["raw"]
                for k,(cap,delay) in KINDS.items():
                    if k!="main" and a not in v["arms"]:continue
                    assert allocate(t["raw"],t["caps"] if cap is None else [cap]*len(t["caps"]),delay).tolist()==t[k]["alloc"]
                    for m in MODES:check_path(t[k][m],t["api"],n)
    assert summary(z)==z["summary"]
    print("Verified 8 origins, 7 periods, 5 repeats. Accrued CNY, valid calls, stable outperformance:",cost,valid,stable(z["summary"]))

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    for k,v in read(HOME/"manifest.json").items():assert sha(ROOT/k)==v,k
    check(read(HOME/"ledger.json"))
