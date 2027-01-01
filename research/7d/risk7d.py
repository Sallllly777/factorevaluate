"""Shared market budget, active risk gate, and a long-only defensive sleeve."""
from common import *
from optimise import constrained
from book import weight

def defence(w):
    f=w.panel.global_fields
    # Prefer liquid low beta / low vol names with relative strength.
    signal=(.4*f[2]+.3*f[4]+.2*f[5]+.1*f[3])[w.index]
    raw=weight(np.where(w.x["member"][:-2:5],signal,np.nan))
    return constrained(w,raw)

def plan(active,bench,safe):
    """Allocation rows are [active,equal,defensive,cash]. Uses only settled daily PnL."""
    assert len(active)==len(bench)==len(safe)
    capital=CAP
    result=[]
    paused=False
    for t in range(0,len(active),5):
        e=max(0,t-1)
        a=np.array(active[:e])/capital
        b=np.array(bench[:e])/capital
        d=np.array(safe[:e])/capital
        nav=1+np.r_[0,np.cumsum(b)]
        draw=1-nav[-1]/nav.max()
        if draw>=.035:paused=True
        if draw<=.015 and b[-10:].sum()>0:paused=False
        # With little history reduce active concentration but no volatility forecast.
        if e<10:
            result.append([.5,.5,0.,0.])
            continue
        active_share=1. if (a-b)[-40:].sum()>0 else 0.
        if active_share and (a-b)[-10:].sum()<0:active_share=.5
        volatility=b[-20:].std()*np.sqrt(252)
        full=1. if volatility<.18 else (.75 if volatility<.28 else .5)
        weak=draw>=.02 or b[-20:].sum()<-.015
        defensive=(d[-20:].sum()>0 and (d-b)[-20:].sum()>0 and d[-5:].sum()>0)
        if paused:
            budget=0.
            part=.25 if defensive else 0.
        elif weak:
            budget=0.
            part=.5 if defensive else 0.
        else:
            budget=full
            part=0.
        result.append([budget*active_share,budget*(1-active_share),part,1-budget-part])
    return np.asarray(result)

def mix(w,b,s,alloc):
    assert (alloc>=0).all() and np.allclose(alloc.sum(axis=1),1)
    return w*alloc[:,0:1]+b*alloc[:,1:2]+s*alloc[:,2:3]

def lock_exposure(alloc,kind):
    x=alloc.copy()
    if kind=="active_only":
        x[:,0]+=x[:,1]
        x[:,1]=0.
    elif kind=="no_weak":
        x[:,0]+=x[:,2]+x[:,3]
        x[:,2:]=0.
    elif kind=="cash":
        x[:,3]+=x[:,2]
        x[:,2]=0.
    else:raise ValueError(kind)
    return x
