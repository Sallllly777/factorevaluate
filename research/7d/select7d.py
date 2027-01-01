"""Lock all decisions, including allocation, before opening test labels."""
from common import *
from ask7d import jobs,digest,valid,FOLDER
from profile7d import prepare
from genes import generate,rule
from audit7d import *
from optimise import budgets
from learn import fit,histories,probability
ARMS="MRNU"
def check(calls,tasks):
    total=0.
    assert len(calls)==2172
    for k,p in jobs(tasks):
        r=calls[k]
        assert r["digest"]==digest(p)
        a=r["choice"]
        assert not a or (len(a)==2 and valid(a[0]) and valid(a[1]) and a[0]!=a[1])
        h,m,c=r["hit"],r["miss"],r["out"]
        assert min(h,m,c)>=0 and h+m<=2000 and c<=240 and r["tariff"] in (1,2)
        assert abs(r["cost"]-(2*h+100*m+400*c)*r["tariff"]/1e8)<1e-10
        total+=r["cost"]
    assert total<=12.86 and sum(bool(r["choice"]) for k,r in calls.items() if k.startswith("p."))>=10
    return total

def get_calls(tasks):
    result={}
    for k,p in jobs(tasks):
        r=read(FOLDER/(k+".json"))
        result[k]={j:r[j] for j in ("choice","digest","cost","tariff","hit","miss","out")}
    check(result,tasks)
    return result

def repair(task):
    down,beta,vol,crowd,fee,edge=task["d"]
    first=4 if beta>vol else 2
    second=7 if crowd>.25 else 6
    a=(first,0,1 if down<0 else 5,int(fee>60),0)
    b=(second,3,3 if edge>0 else 5,1,0)
    return [a,b]

def offers(win,i,task,arm,reply,key):
    if arm=="R":return generate(win,i,task,"M",repair(task),key)
    return generate(win,i,task,arm,reply,key)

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
                call=calls.get(f"d.{o}.{i}.{r}.{arm}",{})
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
                rows.append(dict(pair=pair,direct=num,scores=scores,op=op,review=review,old=ok,
                              p7c=p7c,previous=ok and p7c<.5))
            p,quality=calibrate(blocks,snapshots(np.stack(changes),rv.eqdaily))
            for z,pr in zip(rows,p):
                take,abstain=gate(z["old"],pr,quality)
                z.update(take=take,abstain=abstain,p=float(pr))
            ops=[row["op"] if row["take"] else -1 for row in rows]
            weights=budgets(tr,rv,ops,cache)
            runs.append(dict(rows=rows,quality=quality,api=api,weights=weights))
        result[arm]=runs
    return result

def main():
    src=sources()
    panels=[GenePanel(z) for z in src]
    tasks=read(OUT/"tasks.json")
    calls=get_calls(tasks)
    assert prepare(src,panels)==tasks
    decisions=[]
    for o,(a,b,_) in enumerate(WINDOWS):
        with fees(o):
            result=lock(GeneWindow(src,panels,a),GeneWindow(src,panels,b),tasks[o],calls,o)
            decisions.append(result)
            print(o,result["M"][0]["quality"],flush=True)
            save(OUT/f"selection{o}.json",result)
    save(OUT/"calls.json",calls)
    save(OUT/"decisions.json",decisions)
    print(sha(OUT/"decisions.json"))

if __name__=="__main__":main()
