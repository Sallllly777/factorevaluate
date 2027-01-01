"""Common risk control. Shadow accounts continue even while all positions are flat."""
from base7c import np,CAP

def route(active,benchmark,caps):
    assert len(benchmark)==len(active) and len(caps)==(len(active)+4)//5
    weights=[]
    paused=False
    last=1.
    for t,cap in zip(range(0,len(active),5),caps):
        assert 0<=cap<=1
        if t<21:
            weights.append([float(cap),float(1-cap)])
            continue
        end=t-1
        nav=1+np.r_[0,np.cumsum(benchmark[:end])]/CAP
        draw=1-nav[-1]/nav.max()
        recent=sum(benchmark[end-10:end])
        if draw>=.05:paused=True
        elif draw<=.025 and recent>0:paused=False
        l=max(0,end-60)
        excess=sum(active[l:end])-sum(benchmark[l:end])
        short=sum(active[end-20:end])-sum(benchmark[end-20:end])
        target=1. if excess>0 and short>0 else (.5 if excess>0 else (.25 if short>0 else 0.))
        if paused:
            last=0.
            weights.append([0.,0.])
        else:
            last=min(target,last+.25)
            w=float(last*cap)
            weights.append([w,1-w])
    return np.array(weights)

def mix(w,ew,weights):
    assert weights.min()>=0 and weights.sum(axis=1).max()<=1.0000001
    return w*weights[:,0,None]+ew*weights[:,1,None]
