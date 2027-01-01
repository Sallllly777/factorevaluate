"""Conditional transfer check only. Never use 2024 research cases on 2021."""
import csv
from book import CAP,ROOT,OUT,old,save,read,rank,weight,np,pd
from coverage21 import BASE,h5py
from policy import exposure

def historical(v,sell,rate=2.5,minimum=5,slip=0):
    return np.where(v>0,np.maximum(minimum,v*rate/1e4)+v*(.2+10*sell+slip)/1e4,0.)

def run():
    with (BASE/"bao-2022/supplement/members/2022-01-04.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    assert {r["updateDate"] for r in rows}=={"2021-11-15"}
    start={r["code"].upper().replace(".","") for r in rows}
    ev=read(ROOT/"contracts/hs300_events.json")["events"][0]
    assert ev["effective"]=="2021-12-13" and set(ev["remove"])<=start
    later=(start-set(ev["remove"]))|set(ev["add"])
    names=sorted(start|later)
    tables=[]
    with h5py.File(BASE/"llm_v1/holdout26/stocks.h5","r") as h:
        for sym in names:
            key=sym[2:]+(".XSHG" if sym.startswith("SH") else ".XSHE")
            assert isinstance(h.get(key,getlink=True),h5py.HardLink)
            ds=h[key]
            assert not ds.is_virtual and not ds.external
            days=ds["datetime"]//1000000
            ix=(days>=20210901)&(days<=20211231)
            tables.append(pd.DataFrame(ds[ix],index=days[ix]))
    def wide(k):
        return pd.concat([df[k] for df in tables],axis=1,ignore_index=True).sort_index()
    op,cl,prev,vol,amt,up,down=map(wide,"open close prev_close volume total_turnover limit_up limit_down".split())
    dates=op.index[op.index>=20211115]
    assert len(dates)==35
    members=np.array([[n in (start if day<20211213 else later) for n in names] for day in dates])
    assert (members.sum(axis=1)==300).all()
    def values(v):
        return v.loc[dates].to_numpy()
    assert np.all(values((op>0)&(prev>0)&(cl>0))[members])
    # prev_close reflects ex-right adjustment. Open-to-open return compounded via signal close.
    growth=values((cl/op)*(op/prev).shift(-1))[1:-1]
    assert np.isfinite(growth).all() and (growth>0).all()
    buy=values((op<up)&(vol>0)&(up>down))
    sell=values((op>down)&(vol>0)&(up>down))
    x=dict(prices=values(op),vol=values(vol.rolling(20).mean().fillna(0)),growth=growth,
           final=sell[-1],flags=(buy*1+sell*2)[1:-1],convert=[[] for _ in growth],
           star=np.array([s.startswith("SH688") for s in names]))
    ret=np.log(cl/prev)
    factors=[-ret.rolling(5).sum(),ret.rolling(20).sum(),-ret.rolling(20).std(),amt.rolling(20).mean()]
    books=dict(E=members[:-2:5]/300,A=np.mean([weight(rank(np.where(members,values(f),np.nan))[:-2:5]) for f in factors],axis=0))
    assert all(np.allclose(w.sum(axis=1),1) for w in books.values())
    result=dict(first=int(dates[0]),last=int(dates[-1]),n=len(growth),union=len(names),
                largest_abs_move=float(abs(growth-1).max()),results={})
    original=old.fees
    try:
        old.fees=historical
        for b in (0,10,20):
            def simulate(w):
                return old.simulate(x,w,CAP,band=b/10000)[0]
            changes=np.array(simulate(books["E"])["daily"])/CAP
            scale=np.array([exposure(changes,t) for t in range(0,len(changes),5)])
            for key,w in books.items():
                for label,weights in [("plain",w),("risk",w*scale[:,None])]:
                    s=simulate(weights)
                    result["results"][f"{key}.{b}.{label}"]={k:round(v,2) for k,v in s.items() if k!="daily"}
    finally:
        old.fees=original
    save(OUT/"check21.json",result)
    print({k:v["pnl"] for k,v in result["results"].items()})

if __name__=="__main__":run()
