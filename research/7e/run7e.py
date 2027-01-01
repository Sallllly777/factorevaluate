"""Deployment using only sealed choices and settled shadow feedback."""
from base7e import *
from run7d import portfolio
from risk7d import defence,plan,mix
def settle(x,w,stress,fund):
    if fund:
        from overlay import trades
        return trades(x,w,stress,True)
    z,orders=old.simulate(x,w,CAP,band=BAND,record=True,**(dict(rate=5,slip=5) if stress else {}))
    assert abs(sum(q[4] for q in orders)-z["fees"])<1e-5
    return z,0
from allocation7e import allocate

def deploy(src,panels,dec,y,ix,price,st,halt,locked=None):
    tests=[GeneWindow(src,panels,WINDOWS[o][2]) for o in ix]
    x=cut(src,(1,0,217) if y=="2026" else WINDOWS[ix[0]][2])
    meta={}
    if int(y)<2025 and st is not None:
        from auxrun import flags_for
        (x["flags"],x["final"]),meta=flags_for(x,st,halt)
    fund=int(y)>=2021
    if fund:
        df=price.loc[[int(t.replace("-","")) for t in x["days"]]]
        assert (df.volume>0).all()
        from overlay import attach
        xf=attach(x,df)
    ew=np.vstack([w.bench for w in tests])
    assert np.array_equal(ew,x["member"][:-2:5]/300)
    safe=np.vstack([defence(w) for w in tests])
    def shadow(w):return old.simulate(x,w,CAP,band=BAND)[0]["daily"]
    b,s=shadow(ew),shadow(safe)
    out={}
    if locked:
        passive=np.zeros_like(ew)
        if fund:passive=np.column_stack([passive,np.full(len(ew),.98)])
        out["passive"]={m:settle(xf if fund else x,passive,m=="stress",fund)[0] for m in ("normal","stress")}
    for a in dec[ix[0]]:
        out[a]=[]
        for r in range(5):
            cost=0.
            parts=[]
            caps=[]
            for o,w in zip(ix,tests):
                z=dec[o][a][r]
                cost+=z["api"]
                if a=="E":v=w.bench
                elif a=="B":v=w.targets({})
                elif a=="F":v=w.targets({int(i):j for i,j in z["main"].items()})
                else:v=portfolio(w,z)
                parts.append(v)
                caps.extend([z["forecast"]["cap"]]*len(v))
            w=np.vstack(parts)
            active=shadow(w)
            raw=plan(active,b,s)
            if locked and a!="J":
                raw=np.array(locked[y]["arms"]["H"][r]["raw"])
            record=dict(active=active,api=cost,raw=raw.tolist(),caps=caps)
            for kind,cap,delay,use in [("main",caps,3,fund),("fixed",[.2]*len(w),3,fund),
                    ("full",[1.]*len(w),3,fund),("fast",caps,1,fund),("cash",caps,3,False)]:
                if locked and kind!="main":continue
                alloc=allocate(raw,cap,delay)
                weights=mix(w,ew,safe,alloc)
                if use:weights=np.column_stack([weights,.98*(alloc[:,3]==1)])
                assert weights.min()>=0 and weights.sum(1).max()<1.000001
                row=dict(alloc=alloc.tolist())
                for mode in ("normal","stress"):
                    z,n=settle(xf if use else x,weights,mode=="stress",use)
                    assert abs(sum(z["daily"])-z["pnl"])<1e-5
                    row[mode]=dict(**z,net=z["pnl"]-cost,fills=n)
                record[kind]=row
            out[a].append(record)
    return dict(bench=b,safe=s,days=x["days"],arms=out,flags=meta,fund=fund,origins=ix)

def main():
    from coverage21 import h5py
    dec=read(OUT/"decisions.json")
    assert len(dec)==8
    print("sealed",sha(OUT/"decisions.json"),flush=True)
    src=sources()
    panels=[GenePanel(z) for z in src]
    years={}
    with h5py.File(v7d.OUT/"funds.h5","r") as h:
        f=h["511360.XSHG"]
        assert not f.is_virtual and not f.external
        price=pd.DataFrame(f[:])
        price.index=price.datetime//1000000
    with h5py.File(v7d.OUT/"st_stock_days.h5","r") as st,h5py.File(v7d.OUT/"suspended_days.h5","r") as halt:
        for y,ix in YEARS.items():
            with fees(ix[0]):
                z=years[y]=deploy(src,panels,dec,y,ix,price,st,halt)
                print(y,{a:[round(np.mean([t["main"][m]["net"] for t in rr])) for m in ("normal","stress")] for a,rr in z["arms"].items()},flush=True)
    if (OUT/"years.json").exists():
        prior=read(OUT/"years.json")
        for y,v in prior.items():
            for a,runs in v["arms"].items():
                for i,t in enumerate(runs):
                    assert all(years[y]["arms"][a][i][k]==value for k,value in t.items())
    save(OUT/"years.json",years)

if __name__=="__main__":main()
