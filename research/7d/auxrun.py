"""Observe ST, suspensions and a separately chosen cash alternative on identical paths."""
from overlay import *

def flags_for(x,st,halt):
    mask=x["flags"].copy()
    last=x["final"].copy()
    day=np.array([int(v.replace("-","")) for v in x["days"][1:]])
    meta=dict(st_missing=0,st_days=0,halt_days=0)
    for j,k in enumerate(x["symbols"]):
        if k not in st:meta["st_missing"]+=1
        blocked=np.isin(day,halt[k][:]) if k in halt else np.zeros(len(day),bool)
        special=np.isin(day,st[k][:]) if k in st else np.zeros(len(day),bool)
        mask[special[:-1],j]|=4
        mask[blocked[:-1],j]=0
        if blocked[-1]:last[j]=False
        meta["st_days"]+=int(special.sum())
        meta["halt_days"]+=int(blocked.sum())
    meta["changed"]=int((mask!=x["flags"]).sum())
    return (mask,last),meta

def main():
    src=sources()
    panels=[GenePanel(z) for z in src]
    d=decisions()
    years=read(OUT/"years.json")
    legacy=[read(DIR.parent/k/"ledger.json")["decisions"] for k in ("7b","7c")]
    with h5py.File(OUT/"funds.h5","r") as h:
        name="511360.XSHG"
        assert isinstance(h.get(name,getlink=True),h5py.HardLink)
        assert not h[name].is_virtual and not h[name].external
        price=pd.DataFrame(h[name][:])
        price.index=price.datetime//1000000
    with h5py.File(OUT/"ex_cum_factor.h5","r") as h:
        assert max(h[name]["start_date"])<20210101000000
    result=dict(fund={},restriction={},metadata={})
    with h5py.File(OUT/"st_stock_days.h5","r") as st,h5py.File(OUT/"suspended_days.h5","r") as halt:
        for y,ix in YEARS.items():
            with fees(ix[0]):
                x=cut(src,(1,0,217) if y=="2026" else WINDOWS[ix[0]][2])
                args=(src,panels,d,y,ix,years[y],legacy)
                if y in ("2021","2025","2026"):
                    df=price.loc[[int(t.replace("-","")) for t in x["days"]]]
                    assert len(df)==len(x["days"]) and (df.volume>0).all()
                    result["fund"][y]=replay(*args,df=df)
                    print(y,{a:[round(np.mean([z[k]["net"] for z in v])) for k in ("main","cap")] for a,v in result["fund"][y].items()},flush=True)
                if y in ("2015","2016","2021"):
                    flags,meta=flags_for(x,st,halt)
                    result["metadata"][y]=meta
                    result["restriction"][y]=replay(*args,flags=flags)
                    print(y,meta,flush=True)
    save(OUT/"auxiliary.json",result)
if __name__=="__main__":main()
