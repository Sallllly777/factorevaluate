"""Time-ordered pseudo-deployments, state matching and adverse replacement classifier."""
from base7c import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def state(bench,base):
    b=np.asarray(bench)[-20:]/100
    a=np.asarray(base)[-20:]/100
    return np.array([b.sum()/300,b.std()/100,(a-b).sum()/100])

def features(d,bench,base):
    d=np.asarray(d)[-20:]
    b=np.asarray(bench)[-20:]
    market=state(b,base)
    # all values known by cutoff, no label from the next window
    return [d.sum(),d[-5:].sum(),d.std(),d.min(),d.max(),(d>0).mean(),
            d[b<0].sum(),*market,d.sum()*market[0],d.sum()*market[2]]

def histories(tr):
    ref=tr.trial(-1,-1,BAND)
    base=np.array(ref["daily"])
    bench=np.array(tr.run("equal",BAND)["daily"])
    rows=[]
    for i in range(36):
        r=[]
        for j in range(4):
            z=tr.trial(i,j,BAND)
            d=(np.array(z["daily"])-base)/100
            # Prior signal t-2 is settled on t. Leave two entries unused between feature and label.
            for k in [20,40,60,78]:
                f=features(d[:k],bench[:k],base[:k])
                r.append(dict(op=j,f=f,y=float(d[k+2:k+22].sum())))
        rows.append(r)
    return rows,bench,base

def fit(rows):
    data=[z for parent in rows for z in parent]
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.03,max_iter=500))
    return model.fit([z["f"] for z in data],[int(z["y"]<0) for z in data])

def retrieve(history,z):
    out=[]
    for op in range(4):
        records=[r for r in history if r["op"]==op]
        distance=np.array([np.linalg.norm(np.array(r["f"][7:10])-z) for r in records])
        w=1/(.25+distance**2)
        gains=np.array([r["y"] for r in records])
        out.append([float(np.average(gains,weights=w)),float(np.average(gains<0,weights=w))])
    return out

def probability(model,win,i,op,bench,base):
    d=(np.asarray(win.trial(i,op,BAND)["daily"])-base)/100
    return float(model.predict_proba([features(d,bench,base)])[0,1])

def prepare(src,panels):
    tasks=[]
    for o,(a,b,c) in enumerate(WINDOWS):
        with fees(o):
            tr=Window(src,panels,a)
            assert tr.x["days"][-1]<cut(src,b)["days"][0] and cut(src,b)["days"][-1]<cut(src,c)["days"][0]
            rows,bench,base=histories(tr)
            current=state(bench,base)
            group=[]
            def fmt(values):return [round(float(v),3) for v in values]
            for i in range(36):
                m=[fmt(metrics(tr.trial(i,j,BAND),tr.trial(-1,-1,BAND))[:4]) for j in range(4)]
                group.append(dict(t=m,s=fmt(current),h=[fmt(v) for v in retrieve(rows[i],current)]))
            tasks.append(group)
            print(o,group[0]["s"],flush=True)
    return tasks
if __name__=="__main__":
    src=sources()
    save(OUT/"tasks.json",prepare(src,[Panel(z) for z in src]))
