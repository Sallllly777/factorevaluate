"""Anonymous training-only portfolio diagnostics."""
from common import *
from learn import histories,retrieve,state

def fmt(v):return [round(float(q),3) for q in v]
def describe(win):
    rows,bench,base=histories(win)
    z=state(bench,base)
    out=[]
    for i in range(36):
        w=win.leaf(i,-1)
        # Compare the parent sleeve to a liquid equal-weight shadow on identical dates.
        single=old.simulate(win.x,w,CAP,band=BAND)[0]
        crowd=(np.minimum(w,(win.base*36-w)/35)).sum(axis=1).mean()
        edge=(np.array(single["daily"])-bench)/100
        draw=bench<0
        p=win.panel
        beta=np.nan_to_num(p.style[win.index,:,1])
        vol=np.nan_to_num(p.style[win.index,:,2])
        diagnostics=fmt([edge[draw].mean() if draw.any() else 0,
                         (w*beta).sum(axis=1).mean(),(w*vol).sum(axis=1).mean(),
                         crowd,single["fees"]/100,edge.mean()])
        t=[fmt(metrics(win.trial(i,j,BAND),win.trial(-1,-1,BAND))[:4]) for j in range(4)]
        out.append(dict(t=t,s=fmt(z),h=[fmt(v) for v in retrieve(rows[i],z)],d=diagnostics))
    return out

def prepare(src,panels):
    result=[]
    for o,(a,b,c) in enumerate(WINDOWS):
        with fees(o):
            w=GeneWindow(src,panels,a)
            assert w.x["days"][-1]<cut(src,b)["days"][0] and cut(src,b)["days"][-1]<cut(src,c)["days"][0]
            result.append(describe(w))
            print("profiled",o,len(result[-1]),flush=True)
    return result
if __name__=="__main__":
    src=sources()
    save(OUT/"tasks.json",prepare(src,[GenePanel(z) for z in src]))
