"""Shared data, expression and long-only accounting for 7B."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"7a"))
import longbook as old
from screen import BOOKS,history

OUT=ROOT/".local/7b"
OUT.mkdir(parents=True,exist_ok=True)
SEEDS=sorted(BOOKS)
# [year index, start, end exclusive] in the frozen price arrays
FOLDS=[[(0,48,148),(0,150,205),(0,207,289)],
       [(0,132,232),(0,234,289),(1,0,160)],
       [(1,0,100),(1,102,157),(1,160,217)]]
CAP=1_000_000
BANDS=(0.,.001,.002)
def save(p,x):
    p.write_text(json.dumps(x,allow_nan=False,sort_keys=True,separators=(",",":")),encoding="utf8")
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def data():
    ref=read(ROOT/"reports/neutral_v1.json")
    file=old.SOURCE/"workbench6/private-stock.json"
    assert sha(file)==read(old.OUT/"screen.json")["panel"]
    p=read(file)
    dates=pd.to_datetime(p["dates"])
    pool=pd.read_parquet(old.SOURCE/"runs/supplements-20261226-194324/members_research.parquet").loc[dates]
    ind=pd.read_parquet(old.SOURCE/"runs/research-20261227-092320/industry.parquet").loc[dates,pool.columns]
    b=pd.read_parquet(old.SOURCE/"snapshots"/ref["snapshot"]/"bars.parquet")
    def mat(s):
        return s.unstack("symbol").reindex(columns=pool.columns)
    op=mat(b.open).where(mat(b.trading)==1).where(lambda z:z>0)
    price=op.fillna(mat(b.close).ffill().shift()).loc[dates].fillna(0).to_numpy()
    adj=mat(b.adj_factor).ffill().loc[dates].to_numpy()
    with np.errstate(invalid="ignore",divide="ignore"):
        g=(price*adj)[2:]/(price*adj)[1:-1]
    for t,ev in enumerate(p["convert"]):
        for i,j in ev:g[t,i]=np.nan
    growth=1+np.asarray(p["bp"])/1e4
    assert np.nanmax(np.abs(g-growth))<1e-8
    limits=pd.read_parquet(old.SOURCE/"runs/unified-20261226-200755/verified_limits.parquet")
    final=mat(limits.sell_allowed).loc[dates[-1]].eq(True).to_numpy()&op.loc[dates[-1]].notna().to_numpy()
    a=dict(days=p["dates"],member=pool.to_numpy(bool),ind=ind.fillna("unknown").to_numpy(),growth=growth,
           vol=mat(b.volume).rolling(20,min_periods=10).mean().loc[dates].fillna(0).to_numpy(),
           symbols=list(pool.columns),star=np.array([s.startswith("SH688") for s in pool.columns]),
           prices=price,flags=np.asarray(p["permits"]),convert=p["convert"],final=final,
           scores=p["scores"],styles=p["styles"],offset=0)
    z=read(old.OUT/"extension/panel.json")
    for k in ["member","ind","growth","vol","star","prices","flags","final"]:
        z[k]=np.asarray(z[k])
    z["offset"]=48
    for x in [a,z]:
        assert (x["member"].sum(axis=1)==300).all()
        assert len(x["days"])==len(x["growth"])+2
        assert np.isfinite(x["growth"]).all() and (x["growth"]>0).all()
        assert set(SEEDS)<=x["scores"].keys()
    return a,z

def cut(source,span):
    y,l,r=span
    z=source[y]
    assert 0<=l<r<=len(z["growth"])
    x={k:z[k][l:r+2] for k in ("days","prices","ind","member","vol")}
    x.update({k:z[k][l:r] for k in ("flags","growth","convert")})
    x.update(star=z["star"],symbols=z["symbols"],final=z["final"] if r==len(z["growth"]) else (z["flags"][r]&2)>0)
    return x

def rank(a):
    n=np.isfinite(a).sum(axis=1,keepdims=True)
    r=rankdata(a,axis=1,nan_policy="omit")
    return (2*r-1)/np.maximum(n,1)-1

def smooth(a,n):
    # Causal linear decay, never use a future observation.
    v=np.zeros_like(a);w=np.zeros_like(a)
    for j in range(n):
        b=a[:len(a)-j]
        v[j:]+=np.nan_to_num(b)*(n-j)
        w[j:]+=np.isfinite(b)*(n-j)
    return rank(np.where(np.isfinite(a)&(w>0),v/np.maximum(1,w),np.nan))

def weight(a):
    # Average ties at the top-quintile boundary. Never break ties by security code.
    n=np.isfinite(a).sum(axis=1,keepdims=True)
    k=np.ceil(n/5).astype(int)
    x=np.where(np.isfinite(a),a,-np.inf)
    threshold=np.take_along_axis(np.sort(x),-np.maximum(k,1),axis=1)
    high=x>threshold
    same=(x==threshold)&np.isfinite(a)
    return (high+same*(k-high.sum(axis=1,keepdims=True))/np.maximum(same.sum(axis=1,keepdims=True),1))/np.maximum(k,1)

class Panel:
    def __init__(self,z):
        self.z=z
        self.fields={}
        self.cache={}
        self.paths={}
        for key,v in z["scores"].items():
            r=np.asarray(v,float)
            self.fields[key]=rank(np.where(r>=0,r,np.nan))
        self.style=np.nan_to_num(np.stack([self.fields[k] for k in z["styles"]],axis=-1))
    def signals(self,seed,op):
        key=(seed,op)
        if key in self.cache:return self.cache[key]
        x=self.fields[seed]
        rev=self.fields["rev"]
        if op==-1:a=x
        elif op==0:
            risk=self.style*np.isfinite(x)[:,:,None]
            b=np.einsum("tij,ti->tj",risk,np.nan_to_num(x))
            h=np.einsum("tij,tik->tjk",risk,risk)
            beta=np.einsum("tij,tj->ti",np.linalg.pinv(h),b)
            a=rank(x-np.einsum("tij,tj->ti",risk,beta))
        elif op==1:a=smooth(x,5)
        elif op==2:a=-x
        elif op==3:a=rank(.7*x+.3*rev)
        elif op==4:a=rank(.5*x+.5*self.signals(seed,0))
        elif op==5:a=smooth(x,15)
        elif op==6:a=rank(x-smooth(x,15))
        elif op==7:a=rank(x*(1+.35*self.style[:,:,3]))
        elif op==8:a=smooth(self.signals(seed,0),5)
        elif op==9:a=-self.signals(seed,0)
        elif op==10:a=rank(.7*smooth(x,5)+.3*rev)
        elif op==11:a=rank(x-.35*self.style[:,:,2])
        else:raise ValueError(op)
        self.cache[key]=a
        return a

class Window:
    def __init__(self,source,panels,span):
        self.x=cut(source,span)
        y,l,r=span
        self.panel=panels[y]
        self.index=np.arange(l,r,5)+source[y]["offset"]
        self.bench=self.x["member"][:-2:5].astype(float)/300
        self.sector=[np.unique(row,return_inverse=True)[1] for row in self.x["ind"][:-2:5]]
        self.w={}
        self.base=np.stack([self.leaf(i,-1) for i in range(36)]).mean(axis=0)
        self.trials={}
    def leaf(self,i,op):
        key=(i,op)
        if key not in self.w:
            self.w[key]=weight(self.panel.signals(SEEDS[i],op)[self.index])*self.x["member"][:-2:5]
        return self.w[key]
    def targets(self,choices):
        raw=self.base.copy()
        for i,op in choices.items():
            raw+=(self.leaf(i,op)-self.leaf(i,-1))/36
        d=raw-self.bench
        stock=np.abs(d).max(axis=1)
        industry=np.array([np.abs(np.bincount(k,weights=z)).max() for k,z in zip(self.sector,d)])
        shrink=np.minimum(1,np.minimum(.02/np.maximum(stock,1e-9),.05/np.maximum(industry,1e-9)))
        return np.maximum(self.bench+d*shrink[:,None],0.)
    def run(self,choices,band,**params):
        w=self.bench if choices=="equal" else self.targets(choices)
        return old.simulate(self.x,w,CAP,band=band,**params)[0]
    def trial(self,i,op,band):
        key=(i,op,band)
        if key not in self.trials:
            self.trials[key]=self.run({i:op} if i>=0 else {},band)
        return self.trials[key]

def metrics(result,base):
    # Net deltas in bp of common initial capital. End liquidation is included.
    a=(np.array(result["daily"])-base["daily"])/100
    return [round(float(v),3) for v in (sum(a),sum(a[-20:]),result["dd"]-base["dd"],
            (result["fees"]-base["fees"])/100,(result["traded"]-base["traded"])/10000)]
def score(m):
    return m[0]-.2*max(0,m[2])

def choose_band(train):
    # Only fit on the unchanged parent portfolio, shared by all selection methods.
    return max(BANDS,key=lambda b:train.trial(-1,-1,b)["pnl"]-20*train.trial(-1,-1,b)["dd"])

def prepare(source,panels):
    rows=[]
    for a,b,c in FOLDS:
        win=Window(source,panels,a)
        assert win.x["days"][-1]<cut(source,b)["days"][0] and cut(source,b)["days"][-1]<cut(source,c)["days"][0]
        band=choose_band(win)
        base=win.trial(-1,-1,band)
        tasks=[]
        for i,s in enumerate(SEEDS):
            m=[metrics(win.trial(i,j,band),base) for j in range(4)]
            # 2024 settled repairs mapped to the current operation vocabulary.
            h=[[{0:0,1:4,2:1,3:5,4:2,5:6,6:3,7:7}[op],g,t,r] for op,g,t,r in history(BOOKS[s]["RM"])]
            tasks.append(dict(t=m,h=h))
        rows.append(dict(band=band,tasks=tasks))
        print(a,band,flush=True)
    return rows

if __name__=="__main__":
    src=data()
    typed=[Panel(z) for z in src]
    save(OUT/"tasks.json",prepare(src,typed))
