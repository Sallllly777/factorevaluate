"""Deployment only, reads sealed selections. No internet or re-ranking on test labels."""
from screen7c import ARMS
from genes import *
from policy import approved
from allocation import route,mix
from extras import control
from report7 import interval

ORIGINS={"2025":[0],"2026":[1,2],"2021":[3]}
def code(op):return tuple(op) if isinstance(op,list) else op

def selected(rows,method):
    if method=="half":
        ids=sorted([i for i,row in enumerate(rows) if row["old"]],key=lambda i:rows[i]["p"])
        ids=set(ids[:(len(ids)+1)//2])
    return {i:(code(row["op"]),float(row["old"]) if method=="prior" else
                float(i in ids) if method=="half" else row["q"]) for i,row in enumerate(rows)}

def alternative(win,rows):
    # At most one champion per parent; require a new expression and positive review.
    genes=[win.leaf(i,code(r["op"])) for i,r in enumerate(rows) if r["old"] and isinstance(r["op"],list)]
    if not genes:return win.bench
    active=np.mean(genes,axis=0)
    d=active-win.bench
    industry=np.array([np.abs(np.bincount(k,weights=z)).max() for k,z in zip(win.sector,d)])
    shrink=np.minimum(1,np.minimum(.02/np.maximum(1e-9,np.abs(d).max(axis=1)),.05/np.maximum(1e-9,industry)))
    return np.maximum(win.bench+d*shrink[:,None],0)

def switch(main,alt,weights,daily,b):
    w=main.copy()
    count=0
    for j,(a,e) in enumerate(weights):
        if a+e>0:continue
        end=j*5-1
        assert end>=20
        if (sum(daily[end-20:end])>max(0,sum(b[end-20:end])) and sum(daily[max(0,end-60):end])>0
                and sum(daily[end-5:end])>0):
            w[j]=alt[j]*.25
            count+=1
    return w,count

def label(win,runs):
    ref=win.trial(-1,-1,BAND)
    out={}
    for arm in ARMS:
        out[arm]=[[round(win.trial(i,code(r["op"]),BAND)["pnl"]-ref["pnl"],6)
                   for i,r in enumerate(run["rows"])] for run in runs[arm]]
    return out

def yearly(year,source,panels,d,legacy):
    origins=ORIGINS[year]
    windows=[GeneWindow(source,panels,WINDOWS[o][-1]) for o in origins]
    x=cut(source,(1,0,217) if year=="2026" else WINDOWS[origins[0]][-1])
    ew=np.vstack([w.bench for w in windows])
    assert np.array_equal(ew,x["member"][:-2:5]/300)
    memo={}
    def simulate(w,stress=False):
        assert w.shape==ew.shape and np.isfinite(w).all() and w.min()>=0 and w.sum(axis=1).max()<=1.000001
        key=(hashlib.sha256(w.tobytes()).digest(),stress)
        if key not in memo:
            z,orders=old.simulate(x,w,CAP,band=BAND,record=True,**(dict(rate=5,slip=5) if stress else {}))
            assert abs(sum(r[4] for r in orders)-z["fees"])<1e-5
            assert abs(sum(abs(r[3]) for r in orders)-z["traded"])<1e-4
            assert abs(sum(z["daily"])-z["pnl"])<1e-5
            memo[key]=z
        return memo[key]
    b=simulate(ew)["daily"]
    out={}
    for arm in ["M","N","U","R","B","E","MP","RW","prior","half"]+(["C"] if year!="2021" else []):
        group=[]
        for r in range(5):
            leaves=[]
            satellite=[]
            caps=[]
            api=0.
            for o,w in zip(origins,windows):
                name={"MP":"M","RW":"R","prior":"M","half":"M"}.get(arm,arm)
                if name in ARMS:
                    run=d[o][name][r]
                    choice=selected(run["rows"],arm)
                    a=w.mixed(choice)
                    extra=alternative(w,run["rows"])
                else:
                    a=w.bench if arm=="E" else w.targets({int(i):op for i,op in legacy[o]["C"][0]["main"].items()} if arm=="C" else {})
                    extra=a
                cap=1.
                if arm in ["M","N","RW","prior","half"]:
                    cap=d[o]["N" if arm=="N" else "M"][r]["allocation"]
                if arm in ["M","N","RW","prior","half","MP"]:
                    api+=d[o]["N" if arm=="N" else "M"][r]["api"]
                caps.extend([cap]*len(a))
                leaves.append(a)
                satellite.append(extra)
            full=np.vstack(leaves)
            shadow=simulate(full)
            alloc=route(shadow["daily"],b,caps)
            main=mix(full,ew,alloc)
            alt=np.vstack(satellite)
            backup,n=switch(main,alt,alloc,simulate(alt)["daily"],b)
            flag=control(shadow["daily"],b,"brake")
            past=np.vstack([row if z=="A" else e if z=="E" else e*0 for z,row,e in zip(flag,full,ew)])
            row=dict(api=api,weights=alloc.tolist(),n=n)
            for tag,result in dict(main=simulate(main),plain=shadow,stress=simulate(main,True),brake=simulate(past),backup=simulate(backup)).items():
                row[tag]={k:v for k,v in result.items() if k!="daily" or tag in ["main","plain"]}
            group.append(row)
        out[arm]=group
    return dict(n=len(b),start=x["days"][0],end=x["days"][-1],arms=out)

def compare(y):
    rows={}
    for arm,runs in y["arms"].items():
        def mean(tag):return round(float(np.mean([r[tag]["pnl"]-r["api"] for r in runs])),2)
        out={k:mean(k) for k in ["main","plain","stress","brake","backup"]}
        out.update({k:round(float(np.mean([r["main"][k] for r in runs])),2) for k in ["fees","traded","dd","residual"]})
        out["alt_periods"]=sum(1.*r["n"] for r in runs)/5
        rows[arm]=out
    diff={}
    m=y["arms"]["M"]
    for arm,runs in y["arms"].items():
        if arm=="M":continue
        a=[r["main"]["daily"] for r in m]
        b=[r["main"]["daily"] for r in runs]
        f=np.asarray([r["api"]-v["api"] for r,v in zip(m,runs)])
        gains=(np.asarray(a)-b).sum(axis=1)-f
        diff[arm]=dict(gain=round(float(gains.mean()),2),wins=int(sum(gains>0)),ci=interval(a,b,f,10))
    return dict(mean=rows,vs=diff)

def main():
    src=sources()
    panels=[GenePanel(z) for z in src]
    d=read(OUT/"decisions.json")
    assert sha(OUT/"decisions.json")=="cb7848a8a51d8050eb83d86efb64620692a53c6b7d8bf9bf4fb50a733484d924"
    legacy=read(HERE.parent/"7b/ledger.json")["decisions"]
    years={}
    for year,origins in ORIGINS.items():
        with fees(origins[0]):
            y=years[year]=yearly(year,src,panels,d,legacy)
            y["summary"]=compare(y)
            print(year,{a:z["main"] for a,z in y["summary"]["mean"].items()},flush=True)
    save(OUT/"years.json",years)
    labels=[]
    for o,f in enumerate(WINDOWS):
        with fees(o):labels.append(label(GeneWindow(src,panels,f[2]),d[o]))
        print("audit",o,flush=True)
    save(OUT/"labels.json",labels)
if __name__=="__main__":main()
