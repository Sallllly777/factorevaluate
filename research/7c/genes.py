"""Bounded expression trees for proposals. Only numeric array evaluation is permitted."""
from base7c import *
from book import smooth
from client import valid
import random,hashlib

def canonical(v):
    assert valid(list(v))
    l,op,r,n,flip=v
    if op in (0,1,2) and l>r:
        l,r=r,l
        flip^=int(op==1)
    return l,op,r,n,flip

def combine(a,op,b):
    if op==0:return a+b
    if op==1:return a-b
    if op==2:return a*b
    if op==3:
        q=np.isfinite(a)&np.isfinite(b)
        x=np.where(q,a,0.)
        y=np.where(q,b,0.)
        beta=(x*y).sum(axis=1)/np.maximum(1e-9,(y*y).sum(axis=1))
        return a-beta[:,None]*b
    if op==4:return a*(1+.5*b)
    raise ValueError(op)

class GenePanel(Panel):
    def __init__(self,z):
        super().__init__(z)
        self.global_fields={1:self.fields["rev"],2:-self.fields[z["styles"][2]],
            3:self.fields[z["styles"][3]],4:-self.fields[z["styles"][1]],5:smooth(-self.fields["rev"],20)}
        self.changes={}
    def field(self,i,j):
        seed=SEEDS[i]
        if j==0:return self.fields[seed]
        if j==7:return self.signals(seed,0)
        if j==6:
            if i not in self.changes:
                x=self.fields[seed]
                a=np.full_like(x,np.nan)
                a[5:]=x[5:]-x[:-5]
                self.changes[i]=rank(a)
            return self.changes[i]
        return self.global_fields[j]

class GeneWindow(Window):
    def leaf(self,i,op):
        if type(op) is int:return super().leaf(i,op)
        key=(i,op)
        if key not in self.w:
            l,j,r,k,flip=op
            n=[1,5,15][k]
            past=self.index[:,None]-np.arange(n)
            ix=np.unique(past[past>=0])
            a=self.panel.field(i,l)[ix]
            b=self.panel.field(i,r)[ix]
            val=rank(combine(a,j,b))
            if n>1:
                rows=val[np.searchsorted(ix,np.maximum(0,past))]
                h=np.isfinite(rows)*(past>=0)[:,:,None]*np.arange(n,0,-1)[None,:,None]
                mean=(np.nan_to_num(rows)*h).sum(axis=1)/np.maximum(h.sum(axis=1),1)
                val=np.where(np.isfinite(rows[:,0]),mean,np.nan)
            val=np.where(np.isfinite(self.panel.field(i,0)[self.index]),val,np.nan)
            self.w[key]=weight(-val if flip else val)*self.x["member"][:-2:5]
        return self.w[key]
    def mixed(self,choices):
        # Scale the effect of each changed leaf separately before risk shrinkage.
        raw=self.base.copy()
        for i,(op,q) in choices.items():
            raw+=q*(self.leaf(i,op)-self.leaf(i,-1))/36
        d=raw-self.bench
        sector=np.array([np.abs(np.bincount(k,weights=z)).max() for k,z in zip(self.sector,d)])
        shrink=np.minimum(1,np.minimum(.02/np.maximum(np.abs(d).max(axis=1),1e-9),.05/np.maximum(sector,1e-9)))
        w=np.maximum(self.bench+d*shrink[:,None],0)
        assert w.sum(axis=1).max()<1.000001
        return w

def rule(task):
    # Combine settled analogues with actual training gains.
    effects=[g[0]-.2*max(g[2],0)+2*h[0]*(1-h[1]) for g,h in zip(task["t"],task["h"])]
    a,b,c,d=effects
    l=7 if a>0 else 0
    defensive=2 if task["s"][0]<0 else 4
    f=int(c>max(0,a,b,d))
    yield (l,0,1 if d>0 else defensive,int(b>0),f)
    yield (l,3,4 if a>0 else 3,2 if b>0 else 0,f)
    yield (5,0,defensive,1,0)
    yield (6,4,3,1,0)
    yield (2,1,3,2,0)
    yield (7,0,5,1,0)

def uniform(key):
    rng=random.Random("7C"+str(key))
    for _ in range(16):
        l,r=rng.sample(range(8),2)
        yield (l,rng.randrange(5),r,rng.randrange(3),rng.randrange(2))

def generate(win,i,task,arm,reply,key):
    import itertools
    def fingerprint(op):
        w=win.leaf(i,op)
        return hashlib.sha256(w.round(10).tobytes()).digest()
    seen={fingerprint(op) for op in [-1,0,1,2,3]}
    options=list(rule(task)) if arm=="R" else list(uniform(key)) if arm=="U" else reply[:2]
    picks=[]
    direct=0
    for j,z in enumerate(itertools.chain(options,rule(task),uniform(key))):
        g=canonical(z)
        if g in picks:continue
        fp=fingerprint(g)
        if fp in seen:continue
        seen.add(fp)
        picks.append(g)
        direct+=int(j<len(options))
        if len(picks)==2:break
    assert len(picks)==2
    return picks,direct
