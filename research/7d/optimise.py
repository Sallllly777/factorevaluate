"""Risk-shrunk convex weights. No holdout prices enter estimation."""
from common import *
from scipy.optimize import minimize

def constrained(win,w):
    d=w-win.bench
    sec=np.array([np.abs(np.bincount(k,weights=row)).max() for k,row in zip(win.sector,d)])
    scale=np.minimum(1,np.minimum(.02/np.maximum(1e-9,np.abs(d).max(1)),.05/np.maximum(1e-9,sec)))
    return np.maximum(win.bench+scale[:,None]*d,0)

def optimise(matrix,turn):
    # Rows are sleeve-level daily net excess PnL (bp). Penalise downside covariance,
    # turnover and deviations from equal factor budgets.
    n=matrix.shape[1]
    anchor=np.full(n,1/n)
    down=np.minimum(matrix,0)
    cov=down.T@down/len(down)
    cov/=max(float(np.mean(np.diag(cov))),1e-8)
    mu=np.clip(matrix.mean(0)/np.maximum(matrix.std(0),1.),-.25,.25)
    cost=turn/max(np.mean(turn),1e-8)
    H=cov+5*np.eye(n)
    b=mu-.025*cost+5*anchor
    result=minimize(lambda x:.5*x@H@x-b@x,anchor,jac=lambda x:H@x-b,method="SLSQP",
            constraints=[dict(type="eq",fun=lambda x:x.sum()-1,jac=lambda x:np.ones_like(x))],
            bounds=[(.005,.05)]*n,options=dict(ftol=1e-10,maxiter=100))
    if not result.success:raise ValueError(result.message)
    d=result.x-anchor
    w=anchor+d*min(1.,.45/max(abs(d).sum(),1e-9))
    assert abs(w.sum()-1)<1e-7 and w.min()>=.004999 and w.max()<=.050001
    return w

def budgets(tr,rv,options,cache):
    def stats(i,j):
        if (i,j) not in cache:
            delta=[]
            turnover=0
            for w in (tr,rv):
                r=old.simulate(w.x,w.leaf(i,j),CAP,band=BAND)[0]
                delta.extend((np.array(r["daily"])-w.eqdaily)/100)
                turnover+=r["traded"]/CAP
            cache[i,j]=delta,turnover
        return cache[i,j]
    pairs=[stats(i,j) for i,j in enumerate(options)]
    return optimise(np.array([z[0] for z in pairs]).T,np.array([z[1] for z in pairs])).tolist()
