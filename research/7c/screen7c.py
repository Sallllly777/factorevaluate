"""Selection uses only train/review windows. No deployment labels enter this file."""
from genes import *
from learn import histories,fit,probability,prepare
from policy import approved
from client import jobs,digest,FOLDER
ARMS="RUMN"

def receipts(tasks):
    out={}
    for name,p in jobs(tasks):
        r=read(FOLDER/(name+".json"))
        assert digest(p)==r["digest"]
        a=r["choice"]
        assert not a or (len(a)==3 and valid(a[0]) and valid(a[1]) and a[2] in range(5))
        h,m,o=r["hit"],r["miss"],r["out"]
        assert min(h,m,o)>=0 and h+m<=2000 and o<=240 and r["tariff"] in (1,2)
        assert abs((2*h+100*m+400*o)*r["tariff"]/1e8-r["cost"])<1e-10
        out[name]={k:r[k] for k in ("digest","hit","miss","out","choice","cost","tariff")}
    assert len(out)==1452 and sum(v["cost"] for v in out.values())<=8.60
    assert sum(bool(v["choice"]) for k,v in out.items() if k.startswith("p."))>=10
    return out

def origin(o,src,panels,tasks,calls):
    tr,rv=[GeneWindow(src,panels,span) for span in WINDOWS[o][:2]]
    rows,_,_=histories(tr)
    model=fit(rows)
    bench=np.array(rv.run("equal",BAND)["daily"])
    base=np.array(rv.trial(-1,-1,BAND)["daily"])
    def diff(w,i,j):
        return metrics(w.trial(i,j,BAND),w.trial(-1,-1,BAND))
    result={}
    for arm in ARMS:
        runs=[]
        for r in range(5):
            track=[]
            api=0.
            for i,task in enumerate(tasks):
                rec=calls.get(f"d.{o}.{i}.{r}.{arm}",{})
                reply=rec.get("choice",[])
                api+=rec.get("cost",0.)
                options,direct=generate(tr,i,task,arm,reply,(o,i,r))
                pool=list(range(4))+options
                gains=[score(diff(tr,i,j)) for j in pool]
                k=int(np.argmax(gains))
                op=pool[k]
                val=diff(rv,i,op)
                prior=bool(approved(gains[k],val))
                prob=probability(model,rv,i,op,bench,base)
                accept=prior and prob<.5
                # Confidence scale in [0.5,1]; no additional validation trials.
                track.append(dict(genes=options,direct=direct,w=reply[2]/4 if reply else 1.,
                             scores=gains,op=op,review=val,old=prior,p=prob,
                             q=1-prob if accept else 0.))
            runs.append(dict(rows=track,api=api,allocation=float(np.mean([x["w"] for x in track]))))
        result[arm]=runs
        print("sealed",o,arm,flush=True)
    return result

def main():
    src=sources()
    panels=[GenePanel(x) for x in src]
    tasks=read(OUT/"tasks.json")
    calls=receipts(tasks)
    assert prepare(src,panels)==tasks
    result=[]
    for o in range(4):
        with fees(o):result.append(origin(o,src,panels,tasks[o],calls))
    save(OUT/"decisions.json",result)
    save(OUT/"receipts.json",calls)
    print(sha(OUT/"decisions.json"))
if __name__=="__main__":main()
