"""Exploratory only. Defined after primary scoring. No more model calls or searches."""
from book import (np,data,Window,Panel,OUT,FOLDS,old,cut,read,save,CAP,metrics,score,weight)
from policy import approved,deploy
from functools import lru_cache

def alternative(tr,rv,band,reps,variant):
    @lru_cache(None)
    def trial(which,i,op):
        win=(tr,rv)[which]
        if variant=="sleeve":
            return old.simulate(win.x,win.leaf(i,op),CAP,band=band)[0]
        return win.trial(i,op,band)
    def compare(x,y):
        m=metrics(x,y)
        if variant=="gross":m[0]+=(x["fees"]-y["fees"])/100
        return m
    def diff(which,i,j):
        return compare(trial(which,i,j),trial(which,i,-1))
    out=[]
    for rep in reps:
        keep={}
        for i,pick in enumerate(rep["picks"]):
            candidates=list(range(4))+pick[:2]
            best=max(candidates,key=lambda j:(score(diff(0,i,j)),-j))
            if approved(score(diff(0,i,best)),diff(1,i,best)):keep[i]=best
        checks=[compare(w.run(keep,band),w.trial(-1,-1,band)) for w in (tr,rv)]
        out.append(keep if deploy(*checks) else {})
    return out

def control(active,bench,mode):
    # The shadow portfolios always run in the background. Only settled PnL is used.
    flags=[]
    paused=False
    for t in range(0,len(active),5):
        if t<21:
            flags.append("A")
            continue
        end=t-1
        if mode=="legacy":
            market=sum(bench[end-20:end])
            relative=sum(active[end-20:end])-market
            flags.append("X" if market<0 else ("E" if relative<0 else "A"))
        else:
            nav=1+np.r_[0,np.cumsum(bench[:end])]/CAP
            draw=1-nav[-1]/nav.max()
            if draw>=.05:paused=True
            if draw<=.025:paused=False
            l=max(0,end-60)
            flags.append("X" if paused else ("E" if sum(active[l:end])<sum(bench[l:end]) else "A"))
    return flags

def diagnostic(src,panels,rows,tasks):
    info=[]
    for o,(train,review,test) in enumerate(FOLDS):
        tr,rv,hold=[Window(src,panels,span) for span in (train,review,test)]
        band=tasks[o]["band"]
        arms={}
        for arm in "CM":
            reps=rows[o][arm]
            alt={k:alternative(tr,rv,band,reps,k) for k in ("gross","sleeve")}
            arms[arm]=dict(alt=alt)
        # Independent of selection. Deploy each chosen edit alone in its test segment.
        for arm in "CMNSFU":
            audits=[]
            for rep in rows[o][arm]:
                audit={}
                for stage in ("raw","review","main"):
                    gains=[hold.trial(int(i),op,band)["pnl"]-hold.trial(-1,-1,band)["pnl"]
                           for i,op in rep[stage].items()]
                    audit[stage]=[len(gains),sum(v<0 for v in gains),round(sum(min(0,v) for v in gains),2)]
                audits.append(audit)
            arms.setdefault(arm,{})["audit"]=audits
        info.append(arms)
        print("audited",o,flush=True)
    return info

def overlays(year,src,panels,rows,tasks,info,annual):
    ix=[0] if year==2025 else [1,2]
    windows=[Window(src,panels,FOLDS[o][-1]) for o in ix]
    x=cut(src,(0,207,289) if year==2025 else (1,0,217))
    ew=np.vstack([w.bench for w in windows])
    band=tasks[ix[0]]["band"]
    def evaluate(w,api,stress=False):
        z=old.simulate(x,w,CAP,band=band,**(dict(rate=5,slip=5) if stress else {}))[0]
        return dict(net=round(z["pnl"]-api,2),dd=round(z["dd"],2),fees=round(z["fees"],2))
    out={}
    for arm in "CMBE":
        runs=[]
        for r in range(5):
            z=annual["arms"][arm][r]
            api=z["api"]
            def targets(kind):
                if arm=="E":return ew
                def choices(o):
                    if arm=="B":return {}
                    v=rows[o][arm][r]["main"] if kind=="main" else info[o][arm]["alt"][kind][r]
                    return {int(k):j for k,j in v.items()}
                return np.vstack([w.targets(choices(o)) for o,w in zip(ix,windows)])
            w=targets("main")
            assert abs(evaluate(w,api)["net"]-z["main"]["pnl"]+api)<.01
            row={}
            if arm in "CM":
                for variant in ("sleeve","gross"):
                    row[variant]=evaluate(targets(variant),api)
            for mode in ("legacy","brake"):
                labels=control(z["main"]["daily"],annual["arms"]["E"][r]["main"]["daily"],mode)
                route=np.vstack([a if flag=="A" else b if flag=="E" else b*0 for a,b,flag in zip(w,ew,labels)])
                row[mode]=dict(**evaluate(route,api),labels="".join(labels),stress=evaluate(route,api,True)["net"])
            runs.append(row)
        out[arm]=runs
    return out

def main():
    src=data()
    panels=[Panel(z) for z in src]
    tasks,rows,years=[read(OUT/f"{s}.json") for s in ("tasks","decisions","annual")]
    info=diagnostic(src,panels,rows,tasks)
    more={y:overlays(int(y),src,panels,rows,tasks,info,v) for y,v in years.items()}
    save(OUT/"extras.json",dict(info=info,more=more))
    for y,arms in more.items():
        for a,reps in arms.items():
            print(y,a,{k:round(np.mean([r[k]["net"] for r in reps]),2) for k in reps[0]})

if __name__=="__main__":main()
