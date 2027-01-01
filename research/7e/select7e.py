"""Select by pre-registered routes. No access to deployment returns."""
from base7e import *
from select7d import offers, histories,fit,probability,rolling,calibrate,snapshots,gate,approved,budgets
from run7d import portfolio
from api7e import packet,digest,jobs,FOLDER,d
import argparse

ARMS="ADHRU"
def route(task):
    return "D" if task["d"][0]<0 or task["d"][3]>.25 else "A"

def forecast(delta):
    x=np.array(delta,dtype=float)
    assert len(x)==55 and np.isfinite(x).all()
    chunks=x.reshape(-1,5).sum(1)
    mu=float(chunks.mean())
    se=float(chunks.std(ddof=1)/np.sqrt(len(chunks)))
    return dict(edge=mu,se=se,cap=0. if mu<=0 else (.4 if mu>se else .2))

def predict(w,target):
    def stress(a):return np.array(old.simulate(w.x,a,CAP,band=BAND,rate=5,slip=5)[0]["daily"])
    return forecast(stress(target)-stress(w.bench))

def calls_for(tasks,stop,archive):
    calls={}
    for o in range(stop):
        for i,t in enumerate(tasks[o]):
            for r in range(5):
                for a in "AD":
                    k=f"d.{o}.{i}.{r}.{a}"
                    data=archive[a][f"d.{o}.{i}.{r}.M"] if o<(4 if a=="A" else 6) else read(FOLDER/(k+".json"))
                    assert data["digest"]==digest(packet(t,a))
                    calls[k]={f:data[f] for f in ("choice","hit","miss","out","tariff","cost","digest")}
    return calls

def lock(tr,rv,tasks,calls,o):
    for w in (tr,rv):
        w.eqdaily=np.asarray(w.run("equal",BAND)["daily"])
    hist,_,base=histories(tr)
    prevmodel=fit(hist)
    rvbase=np.asarray(rv.trial(-1,-1,BAND)["daily"])
    def delta(w,i,j,b):return (np.asarray(w.trial(i,j,BAND)["daily"])-b)/100
    common=np.stack([delta(tr,i,j,base) for i in range(36) for j in range(4)])
    blocks=rolling(common,tr.eqdaily)
    cache={}
    result={}
    for arm in ARMS:
        runs=[]
        for r in range(5):
            rows=[]
            changes=[]
            api=0.
            for i,task in enumerate(tasks):
                source=route(task) if arm=="H" else arm
                call=calls[f"d.{o}.{i}.{r}.{source}"] if source in "ADJ" else {}
                api+=call.get("cost",0.)
                pair,num=offers(tr,i,task,arm,call.get("choice",[]),(o,i,r))
                candidates=list(range(4))+pair
                scores=[]
                for j in candidates:
                    x=metrics(tr.trial(i,j,BAND),tr.trial(-1,-1,BAND))
                    d=delta(tr,i,j,base)
                    # Gain on market down days rewards complementarity; fees already included.
                    scores.append(float(score(x)+.25*d[tr.eqdaily<0].sum()))
                k=int(np.argmax(scores))
                op=candidates[k]
                review=metrics(rv.trial(i,op,BAND),rv.trial(-1,-1,BAND))
                changes.append(delta(rv,i,op,rvbase))
                p7c=probability(prevmodel,rv,i,op,rv.eqdaily,rvbase)
                ok=bool(approved(scores[k],review))
                rows.append(dict(source=source,pair=pair,direct=num,scores=scores,op=op,review=review,old=ok,
                              p7c=p7c,previous=ok and p7c<.5))
            p,quality=calibrate(blocks,snapshots(np.stack(changes),rv.eqdaily))
            for z,pr in zip(rows,p):
                take,abstain=gate(z["old"],pr,quality)
                z.update(take=take,abstain=abstain,p=float(pr))
            ops=[row["op"] if row["take"] else -1 for row in rows]
            weights=budgets(tr,rv,ops,cache)
            run=dict(rows=rows,quality=quality,api=api,weights=weights)
            run["forecast"]=predict(rv,portfolio(rv,run))
            runs.append(run)
        result[arm]=runs
    return result


def main(stop,start):
    src=sources()
    panels=[GenePanel(z) for z in src]
    tasks=read(OUT/"tasks.json")
    archive={"A":read(HOME.parent/"7c/ledger.json")["receipts"],"D":read(HOME.parent/"7d/ledger.json")["calls"]}
    calls=calls_for(tasks,stop,archive)
    legacy=read(HOME.parent/"7b/ledger.json")["decisions"]
    for o in range(start,stop):
        a,b,_=WINDOWS[o]
        with fees(o):
            rv=GeneWindow(src,panels,b)
            result=lock(GeneWindow(src,panels,a),rv,tasks[o],calls,o)
            result["B"]=[dict(api=0,forecast=predict(rv,rv.targets({})))]*5
            result["E"]=[dict(api=0,forecast=forecast([0]*55))]*5
            if o<3:
                result["F"]=[dict(api=0,main=z["main"],forecast=predict(rv,rv.targets({int(i):j for i,j in z["main"].items()}))) for z in legacy[o]["C"]]
            save(OUT/f"selection{o}.json",result)
            print(o,sum(route(t)=="D" for t in tasks[o]),[z["forecast"]["cap"] for z in result["H"]],flush=True)
    if stop==8:
        for k,p in list(jobs(tasks))[:12]:
            z=read(FOLDER/(k+".json"))
            assert z["digest"]==digest(p)
            calls[k]={f:z[f] for f in ("choice","hit","miss","out","tariff","cost","digest")}
        save(OUT/"calls.json",calls)
        save(OUT/"decisions.json",[read(OUT/f"selection{o}.json") for o in range(8)])
        print(sha(OUT/"decisions.json"))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--stop",type=int,default=8)
    a=parser.parse_args()
    main(a.stop,a.start)
