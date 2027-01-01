"""Development simulations only. No brokerage connection. All personal data stays local."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from screen import OUT, ROOT, HOME, BOOKS

SOURCE=ROOT.parent/"factor_evolution"/".local"
CAPS=(1_000_000,5_000_000,10_000_000)

def load():
    ref=json.loads((ROOT/"reports/neutral_v1.json").read_bytes())
    import hashlib
    panel=(SOURCE/"workbench6/private-stock.json").read_bytes()
    screen=json.loads((OUT/"screen.json").read_bytes())
    assert hashlib.sha256(panel).hexdigest()==screen["panel"]
    p=json.loads(panel)
    dates=pd.to_datetime(p["dates"][207:])
    pool=pd.read_parquet(SOURCE/"runs/supplements-20261226-194324/members_research.parquet").loc[dates]
    assert pool.sum(axis=1).eq(300).all() and pool.shape==(84,426)
    ind=pd.read_parquet(SOURCE/"runs/research-20261227-092320/industry.parquet").loc[dates,pool.columns]
    b=pd.read_parquet(SOURCE/"snapshots"/ref["snapshot"]/"bars.parquet")
    def mat(s):
        return s.unstack("symbol").reindex(columns=pool.columns)
    op=mat(b.open).where(mat(b.trading)==1).where(lambda x:x>0)
    prices=op.fillna(mat(b.close).ffill().shift()).loc[dates].fillna(0).to_numpy()
    adj=mat(b.adj_factor).ffill().loc[dates].to_numpy()
    volume=mat(b.volume).rolling(20,min_periods=10).mean().loc[dates].fillna(0).to_numpy()
    conv=p["convert"][207:]
    bp=np.asarray(p["bp"][207:])/1e4
    # Prove column alignment against the frozen next-opening growth matrix.
    with np.errstate(divide="ignore",invalid="ignore"):
        g=(prices*adj)[2:]/(prices*adj)[1:-1]
    for i,changes in enumerate(conv):
        for j,k in changes:
            assert pool.columns[j]=="SH601989" and pool.columns[k]=="SH600150"
            g[i,j]=np.nan
    assert np.nanmax(np.abs(g-1-bp))<1e-8
    sell_end=pd.read_parquet(SOURCE/"runs/unified-20261226-200755/verified_limits.parquet")
    sell_end=mat(sell_end.sell_allowed).loc[dates[-1]].eq(True).to_numpy() & op.loc[dates[-1]].notna().to_numpy()
    elig=(np.asarray(p["scores"]["rev"][207:])>=0)&pool.to_numpy()[:82]
    return dict(days=p["dates"][207:],ind=ind.fillna("unknown").to_numpy(),symbols=list(pool.columns),
                member=pool.to_numpy(),eligible=elig,prices=prices,vol=volume,growth=1+bp,convert=conv,
                final=sell_end,flags=np.asarray(p["permits"][207:]),star=np.array([s.startswith("SH688") for s in pool.columns]))

def targets(x,ids,top):
    width=len(x["symbols"])
    weights=[]
    crossing=0.
    old=None
    for j,t in enumerate(range(0,len(x["growth"]),5)):
        base=x["member"][t].astype(float)/300
        rows=np.zeros((len(ids),width))
        for k,key in enumerate(ids):
            picks=top[key][j]
            assert all(x["member"][t][p] for p in picks)
            if picks:rows[k,picks]=1/len(picks)
        raw=rows.mean(axis=0)
        # Shrink the entire vector toward the point-in-time equal-weight benchmark.
        delta=raw-base
        sectors=np.unique(x["ind"][t],return_inverse=True)[1]
        dev=np.bincount(sectors,weights=delta)
        scale=min(1,.02/max(1e-12,np.abs(delta).max()),.05/max(1e-12,np.abs(dev).max()))
        rows=(base+scale*(rows-base))/len(ids)
        if old is not None:
            # This identity measures offsetting target changes only, before fills or drift.
            d=rows-old
            crossing+=(np.abs(d).sum()-np.abs(d.sum(axis=0)).sum())/2
        old=rows
        weights.append(rows.sum(axis=0))
    return np.array(weights),crossing

def fees(v,sell,rate=2.5,minimum=5,slip=0):
    # Broker commission includes regulatory and exchange fees. Transfer charged separately.
    return np.where(v>0,np.maximum(minimum,v*rate/1e4)+v*(.1+5*sell+slip)/1e4,0.)

def simulate(x,W,capital,band=0,rate=2.5,slip=0,record=False,minimum=5):
    cash=float(capital)
    holding=np.zeros(W.shape[1])
    daily=[];orders=[]
    cost=turn=blocked=0.
    previous=cash
    for t in range(len(x["growth"])+1):
        end=t==len(x["growth"])
        if end or t%5==0:
            price=x["prices"][t+1]
            nav=cash+holding.sum()
            goal=np.zeros_like(holding) if end else W[t//5]*nav
            diff=goal-holding
            # Only trade at rebalance or final closeout, sell before buy. T+1 by construction.
            allow=x["final"] if end else np.where(diff<0,x["flags"][t]&2,(x["flags"][t]&1)*((x["flags"][t]&4)==0))
            request=np.where((goal==0)|(np.abs(diff)>band*nav),diff,0.)
            cap=x["vol"][t]*.05
            valid=(price>0)&(allow>0)
            units=np.minimum(np.abs(request)/np.where(valid,price,1),cap)
            qty=np.where(x["star"],np.where(units>=200,np.floor(units),0),np.floor(units/100)*100)
            value=np.where(valid,qty*price,0.)
            # Residual holdings represent adjusted total-return value. Exit odd remainders together.
            clear=(goal==0)&valid&(holding<=cap*price)
            value=np.where(clear,holding,value)
            sell=diff<0
            charges=fees(value,sell,rate,minimum,slip)
            cash+=np.sum((value-charges)[sell])
            buy=np.flatnonzero(~sell & (value>0))
            if np.sum((value+charges)[buy])>cash:
                # Stable priority by unmet notional, no forward liquidity data.
                for i in buy[np.argsort(-diff[buy],kind="stable")]:
                    if value[i]+charges[i]<=cash:cash-=value[i]+charges[i]
                    else:value[i]=charges[i]=0.
            else:cash-=np.sum((value+charges)[buy])
            assert cash>=-1e-6
            delta=np.where(sell,-value,value)
            holding+=delta
            assert holding.min()>=-1e-6
            blocked+=np.abs(request-delta).sum()
            cost+=charges.sum()
            turn+=value.sum()
            if record:
                orders.extend((x["days"][t+1],x["symbols"][i],request[i],delta[i],charges[i]) for i in np.flatnonzero(request))
        if not end:
            holding*=x["growth"][t]
            for a,b in x["convert"][t]:
                holding[b]+=holding[a]
                holding[a]=0
        nav=cash+holding.sum()
        daily.append(float(nav-previous))
        previous=nav
    closeout=daily.pop()
    daily[-1]+=closeout
    assert abs(sum(daily)-(cash+holding.sum()-capital))<1e-5
    wealth=np.r_[capital,capital+np.cumsum(daily)]
    return dict(pnl=float(nav-capital),fees=float(cost),traded=float(turn),unfilled=float(blocked),
                residual=float(holding.sum()),dd=float((1-wealth/np.maximum.accumulate(wealth)).max()*1e4),
                daily=daily),orders

def main():
    folder=OUT
    if "--transfer" in sys.argv:
        folder=OUT/"extension"
        x=json.loads((folder/"panel.json").read_bytes())
        del x["scores"]
        for k in ["ind","member","growth","prices","vol","flags","final","star"]:
            x[k]=np.asarray(x[k])
    else:
        x=load()
    top=json.loads((folder/"top.json").read_bytes())
    report=json.loads((OUT/"screen.json").read_bytes())
    ids={"base":list(BOOKS)}
    for arm in report["daily"]:
        ids[arm]=[row["choice"] for row in report["rows"] if row["arm"]==arm]
    from vote import choices
    ids.update(choices(report,json.loads((OUT/"pairs.json").read_bytes())))
    benchmark=x["member"][:-2:5].astype(float)/300
    out={};records=[]
    for name in ["equal",*ids]:
        W,cross=(benchmark,0.) if name=="equal" else targets(x,ids[name],top)
        out[name]={"offset":float(cross)}
        for label,capital,band,rate,slip in [
            ("primary",CAPS[0],0,2.5,0),("buffer",CAPS[0],.001,2.5,0),
            ("5m",CAPS[1],0,2.5,0),("10m",CAPS[2],0,2.5,0),
            ("stress",CAPS[0],0,5,5),("floor",CAPS[0],0,.541,0)]:
            result,orders=simulate(x,W,capital,band,rate,slip,label=="primary")
            if label!="primary":del result["daily"]
            records.extend((name,*row) for row in orders)
            out[name][label]=result
    pd.DataFrame(records,columns=["arm","date","symbol","requested","filled","fee"]).to_csv(folder/"orders.csv",index=False)
    (folder/"long.json").write_text(json.dumps(out,allow_nan=False))
    for k in ["equal","base","RM","C","M0","M1","M2","M3","M4"]:
        print(k,{key:round(z["pnl"],1) for key,z in out[k].items() if key!="offset"},round(out[k]["primary"]["fees"],2))
if __name__=="__main__":
    main()
