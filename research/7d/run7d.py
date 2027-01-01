"""Held-out simulation. The only new information after selection is lagged market feedback."""
from common import *
from optimise import constrained
from risk7d import defence,plan,mix,lock_exposure
from extras import control
from evaluate7c import code,label
from report7 import interval
from audit7d import inspect_labels
import hashlib

def decisions():
    d=read(OUT/"decisions.json")
    assert len(d)==6 and sha(OUT/"decisions.json")=="ba5ad686280760162f107ab78194f4a45c66d150710f37ff19eb00d5649ba099"
    return d

def groups(year):
    return list("MNRUBE")+([] if year in ("2015","2016") else (["L"] if year=="2021" else ["L","C"]))

def portfolio(w,run,kind="full"):
    rows=run["rows"]
    target=np.zeros_like(w.base)
    for i,z in enumerate(rows):
        op=code(z["op"])
        accept=z["take"]
        if kind=="remove" and type(op) is tuple:accept=False
        if kind=="previous":accept=z["previous"]
        if kind=="old":accept=z["old"]
        if kind=="parent":accept=False
        q=1/36 if kind=="uniform" else run["weights"][i]
        target+=q*w.leaf(i,op if accept else -1)
    return constrained(w,target)

def screens(src,panels,d):
    result=[]
    for o,(_,_,span) in enumerate(WINDOWS):
        y,l,u=span
        with fees(o):
            result.append({k:label(GeneWindow(src,panels,(y,l,end)),d[o]) for k,end in [("twenty",l+20),("full",u)]})
    return result

def diagnostics(d,labels):
    return {year:{h:{a:inspect_labels([r for o in ix for r in d[o][a]],
            [v for o in ix for v in labels[o][h][a]]) for a in "MNRU"}
            for h in ("twenty","full")} for year,ix in YEARS.items()}

def simulate_year(src,panels,d,year,legacy):
    indices=YEARS[year]
    tests=[GeneWindow(src,panels,WINDOWS[o][2]) for o in indices]
    x=cut(src,(1,0,217) if year=="2026" else WINDOWS[indices[0]][2])
    ew=np.vstack([w.bench for w in tests])
    assert np.array_equal(ew,x["member"][:-2:5]/300)
    defensive=np.vstack([defence(w) for w in tests])
    cache={}
    def simulate(w,stress=False):
        assert np.isfinite(w).all() and w.min()>=0 and w.sum(axis=1).max()<=1.000001
        key=(hashlib.sha256(w.tobytes()).digest(),stress)
        if key not in cache:
            z,orders=old.simulate(x,w,CAP,band=BAND,record=True,**(dict(rate=5,slip=5) if stress else {}))
            assert abs(sum(q[4] for q in orders)-z["fees"])<1e-5
            assert abs(sum(abs(q[3]) for q in orders)-z["traded"])<1e-4
            assert abs(sum(z["daily"])-z["pnl"])<1e-5
            z["fills"]=int(sum(q[3]!=0 for q in orders))
            cache[key]=z
        return cache[key]
    b=simulate(ew)["daily"]
    safe=simulate(defensive)["daily"]
    arms={}
    for arm in groups(year):
        runs=[]
        for r in range(5):
            parts=[]
            cost=0.
            for o,w in zip(indices,tests):
                if arm=="E":a=w.bench
                elif arm=="B":a=w.targets({})
                elif arm=="C":a=w.targets({int(i):j for i,j in legacy[0][o]["C"][r]["main"].items()})
                elif arm=="L":
                    rr=legacy[1][o]["M"][r]
                    a=w.mixed({i:(code(z["op"]),z["q"]) for i,z in enumerate(rr["rows"])})
                    cost+=rr["api"]
                else:
                    rr=d[o][arm][r]
                    a=portfolio(w,rr)
                    cost+=rr["api"]
                parts.append(a)
            w=np.vstack(parts)
            shadow=simulate(w)
            weights=plan(shadow["daily"],b,safe)
            target=mix(w,ew,defensive,weights)
            mode=control(shadow["daily"],b,"brake")
            past=np.vstack([p if z=="A" else e if z=="E" else e*0 for z,p,e in zip(mode,w,ew)])
            row=dict(api=cost,allocation=weights.tolist(),shadow=shadow,main=simulate(target),
                     stress=simulate(target,True),brake=simulate(past),cash=simulate(mix(w,ew,defensive,lock_exposure(weights,"cash"))),
                     no_weak=simulate(mix(w,ew,defensive,lock_exposure(weights,"no_weak"))),
                     no_active=simulate(mix(w,ew,defensive,lock_exposure(weights,"active_only"))))
            if arm in ("M","R"):
                for kind in ("remove","uniform","old","previous","parent"):
                    tmp=np.vstack([portfolio(win,d[o][arm][r],kind) for o,win in zip(indices,tests)])
                    row[kind]=simulate(mix(tmp,ew,defensive,weights))
                    if kind=="uniform":
                        alt=plan(simulate(tmp)["daily"],b,safe)
                        row["reflow"]=simulate(mix(tmp,ew,defensive,alt))
            runs.append({k:v if k in ("api","allocation","main","shadow","remove","brake","stress")
                         else {j:t for j,t in v.items() if j!="daily"} for k,v in row.items()})
        arms[arm]=runs
    return dict(start=x["days"][0],end=x["days"][-1],n=len(b),benchmark=b,safe=safe,arms=arms)

def compare(y):
    mean={}
    diff={}
    m=y["arms"]["M"]
    def paired(a,k):
        x=[z["main"]["daily"] for z in m]
        b=[z[k]["daily"] for z in a]
        f=np.array([z["api"]-t["api"] for z,t in zip(m,a)])
        v=np.sum(np.asarray(x)-b,axis=1)-f
        return dict(net=round(float(v.mean()),2),wins=int(sum(v>0)),ci=interval(x,b,f,10))
    for a,runs in y["arms"].items():
        row={k:round(float(np.mean([r[k]["pnl"]-r["api"] for r in runs])),2)
             for k in runs[0] if k not in ("api","allocation")}
        for k in ["fees","fills","dd","traded","residual"]:
            row[k]=round(float(np.mean([r["main"][k] for r in runs])),2)
        row["exposure"]=round(float(np.mean([1-x[3] for r in runs for x in r["allocation"]])),4)
        mean[a]=row
        if a!="M":diff[a]=paired(runs,"main")
    diff["remove"]=paired(m,"remove")
    return dict(mean=mean,vs=diff)

def main():
    d=decisions()
    src=sources()
    panels=[GenePanel(z) for z in src]
    legacy=[read(DIR.parent/k/"ledger.json")["decisions"] for k in ("7b","7c")]
    years={}
    for y,ix in YEARS.items():
        with fees(ix[0]):
            z=years[y]=simulate_year(src,panels,d,y,legacy)
            z["summary"]=compare(z)
            print(y,{a:v["main"] for a,v in z["summary"]["mean"].items()},flush=True)
    save(OUT/"years.json",years)
    t=screens(src,panels,d)
    save(OUT/"labels.json",t)
    save(OUT/"diagnostic.json",diagnostics(d,t))
if __name__=="__main__":main()
