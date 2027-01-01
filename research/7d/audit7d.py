"""Out-of-time calibration with an explicit abstain outcome."""
from common import *
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from policy import approved

def balanced(errors,allow):
    y=np.asarray(errors,bool)
    a=np.asarray(allow,bool)
    return float(((~a)[y].mean()+a[~y].mean())/2) if y.any() and (~y).any() else .5

def snapshots(matrix,market):
    d=np.asarray(matrix)[:,-12:]
    b=np.asarray(market)[-12:]
    x=np.stack([d.mean(1),d[:,-4:].mean(1),d.std(1),(d>0).mean(1),d.min(1),
        np.minimum(d,0).mean(1),d[:,b<0].sum(1)/12,d.max(1)],axis=1)
    return np.clip((x-x.mean(0))/np.maximum(x.std(0),1e-7),-3,3)

def rolling(matrix,market):
    blocks=[]
    for end in (12,34,56,78):
        x=snapshots(matrix[:,:end],market[:end])
        y=(matrix[:,end+2:end+22].sum(1)<0).astype(float)
        blocks.append((x,y))
    return blocks

def fit_ridge(blocks):
    x=np.vstack([s for s,y in blocks])
    y=np.concatenate([y for s,y in blocks])
    return np.linalg.solve(x.T@x+len(x)*np.eye(x.shape[1]),x.T@(y-y.mean()))

def calibrate(blocks,x):
    # Monotone logistic calibration on prior prequential scores only.
    pred=[]
    for j in range(1,len(blocks)+1):
        test=x if j==len(blocks) else blocks[j][0]
        raw=test@fit_ridge(blocks[:j])
        if j>1:
            scores=np.concatenate(pred)
            y=np.concatenate([b for _,b in blocks[1:j]])
            mu=(y.sum()+2)/(len(y)+4)
            slopes=np.array([0.,.5,1.,2.,4.])
            estimates=expit(logit(mu)+scores[:,None]*slopes)
            slope=slopes[np.argmin(((estimates-y[:,None])**2).mean(0))]
            p=expit(logit(mu)+slope*raw)
            if j<len(blocks):
                actual=blocks[j][1]
                base=round(float(((actual-mu)**2).mean()),7)
                brier=round(float(((actual-p)**2).mean()),7)
                auc=float(roc_auc_score(actual,p)) if np.unique(actual).size==2 else .5
                checks.append([brier,base,auc])
        else:checks=[]
        pred.append(raw)
    reliable=np.mean([u-v for u,v,a in checks])<0 and np.mean([a for u,v,a in checks])>=.55
    return p,dict(checks=checks,ok=bool(reliable),slope=float(slope),prior=float(mu))

def gate(prior,p,quality):
    # Do not promote a candidate that failed review. No veto based on a weak model.
    abstain=not quality["ok"] or abs(p-.5)<.1
    return bool(prior and (abstain or p<.5)),bool(abstain)

def inspect_labels(results,labels):
    rows=[z for rep in results for z in rep["rows"]]
    y=np.array(labels).ravel()<0
    out={}
    for k in ["old","previous","take"]:
        a=np.array([z[k] for z in rows])
        out[k]=dict(accuracy=float((a!=y).mean()),balanced=balanced(y,a),accepted=int(a.sum()),
                   wrong=int((a&y).sum()),miss=int((~a&~y).sum()),n=len(a))
    for k in ["p","p7c"]:
        p=np.array([z[k] for z in rows])
        out[k]=dict(auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else .5,
                    brier=float(((p-y)**2).mean()))
    out["abstain"]=sum(z["abstain"] for z in rows)
    return out
