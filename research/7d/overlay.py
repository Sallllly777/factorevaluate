"""Secondary cost stress and ST cross-check; no reselection."""
from run7d import *
from coverage21 import h5py

def attach(x,df):
    x=x.copy()
    op=df.open.to_numpy()
    assert np.isfinite(op).all() and op.min()>0 and len(op)==len(x["days"])
    # Cash product selected before looking at prices. No distributions reinvested.
    growth=op[2:]/op[1:-1]
    assert np.max(abs(growth-1))<.05
    x["vol"]=np.column_stack([x["vol"],df.volume.rolling(20,min_periods=1).mean()])
    x["prices"]=np.column_stack([x["prices"],op])
    x["star"]=np.r_[x["star"],False]
    x["growth"]=np.column_stack([x["growth"],growth])
    flag=((df.volume>0)&(df.open<df.limit_up)).astype(int)+2*((df.volume>0)&(df.open>df.limit_down)).astype(int)
    x["flags"]=np.column_stack([x["flags"],flag.values[1:-1]])
    x["final"]=np.r_[x["final"],bool(flag.iloc[-1]&2)]
    x["symbols"]=list(x["symbols"])+["fund"]
    return x

def trades(x,w,stress,etf):
    current=old.fees
    def charges(v,sell,rate,minimum,slip):
        cost=current(v,sell,rate,minimum,slip)
        if v[-1]>0:cost[-1]=max(minimum,v[-1]*rate/1e4)+v[-1]*slip/1e4
        return cost
    try:
        if etf:old.fees=charges
        z,orders=old.simulate(x,w,CAP,band=BAND,record=True,**(dict(rate=5,slip=5) if stress else {}))
    finally:old.fees=current
    assert abs(sum(q[4] for q in orders)-z["fees"])<1e-5
    n=sum(int(r[1]=="fund" and abs(r[3])>0) for r in orders)
    return z,n

def replay(src,panels,d,y,ix,year,legacy,df=None,flags=None):
    tests=[GeneWindow(src,panels,WINDOWS[o][-1]) for o in ix]
    x=cut(src,(1,0,217) if y=="2026" else WINDOWS[ix[0]][2])
    ew=np.vstack([w.bench for w in tests])
    defensive=np.vstack([defence(w) for w in tests])
    if df is not None:x=attach(x,df)
    if flags is not None:x["flags"],x["final"]=flags
    out={}
    for a,runs in year["arms"].items():
        results=[]
        for r,record in enumerate(runs):
            def compose(o,w):
                if a=="E":return w.bench
                if a=="B":return w.targets({})
                if a=="C":return w.targets({int(i):j for i,j in legacy[0][o]["C"][r]["main"].items()})
                if a=="L":return w.mixed({i:(code(v["op"]),v["q"]) for i,v in enumerate(legacy[1][o]["M"][r]["rows"])})
                return portfolio(w,d[o][a][r])
            active=np.vstack([compose(o,w) for o,w in zip(ix,tests)])
            weights=np.array(record["allocation"])
            row={}
            for key,fraction in [("main",1.),("cap",.2)]:
                w=mix(active*fraction+ew*(1-fraction),ew,defensive,weights)
                if df is not None:w=np.column_stack([w,.98*(weights[:,3]==1.)])
                z,n=trades(x,w,False,df is not None)
                t,_=trades(x,w,True,df is not None)
                row[key]=dict(net=z["pnl"]-record["api"],dd=z["dd"],fees=z["fees"],stress=t["pnl"]-record["api"],
                             trades=n,residual=z["residual"],daily=z["daily"])
            results.append(row)
        out[a]=results
    return out
