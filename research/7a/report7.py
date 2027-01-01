"""Save an anonymous development ledger. Excludes orders, assets and balances."""
from screen import HOME,OUT,BOOKS,jobs
import hashlib, json
from provider7 import readback
import numpy as np

def read(name):
    return json.loads((OUT/name).read_bytes())

def interval(a,b,fee,block):
    # Resample whole deployment replicas, then common calendar blocks.
    x=np.asarray(a)-np.asarray(b)
    r,n=x.shape
    rng=np.random.default_rng(701+block)
    amounts=[]
    for _ in range(50):
        sel=rng.integers(r,size=(100,r))
        t=(rng.integers(n,size=(100,(n+block-1)//block,1))+np.arange(block)).reshape(100,-1)[:,:n]%n
        daily=x[sel].mean(axis=1)
        amounts.extend(np.take_along_axis(daily,t,axis=1).sum(axis=1)-np.broadcast_to(fee,(r,))[sel].mean(axis=1))
    return np.percentile(amounts,[2.5,97.5]).round(2).tolist()

def bundle():
    s=read("screen.json")
    pairs=read("pairs.json")
    assert s["pairs"]==hashlib.sha256((OUT/"pairs.json").read_bytes()).hexdigest()
    receipts={}
    for name,seed,i,arm,p in jobs():
        r=readback(name,p)
        if name.startswith("dev"):
            assert pairs[seed][arm+str(i)]["receipt"]==r
        receipts[name]=r
    costs={k:0 for k in s["summary"]}
    costs["LM"]=sum(g["receipt"]["cost"] for b in BOOKS.values() for g in b["LM"]["rounds"])
    for row in pairs.values():
        for k,v in row.items():
            if "receipt" in v:
                costs[k]+=v["receipt"]["cost"]
    for k in list(costs):
        if "+" in k:costs[k]=costs[k.split("+")[0]]
    costs.update(base=0,equal=0)
    cohorts={"M":["M"+str(i) for i in range(5)],"N":["N"+str(i) for i in range(5)],
             "S":["S"+str(i) for i in range(5)],"U":["U"+str(i) for i in range(5)]}
    from vote import select
    votes={g+"vote":{s:select(v,g) for s,v in pairs.items()} for g in "MNSU"}
    for g,v in votes.items():
        costs[g]=sum(costs[k] for k in cohorts[g[0]])
        print(g,"consensus",sum(x!="C" for x in v.values()))
    report=dict(votes=votes,screen=s,receipts=receipts,costs=costs,cohorts=cohorts,coverage21=read("coverage21.json"),
                years={},bench=read("benchmark.json") if (OUT/"benchmark.json").exists() else [])
    for year,file in [("2025","long.json"),("2026","extension/long.json")]:
        if not (OUT/file).exists():continue
        accounts=read(file)
        cmp={}
        for lhs,rhs in [("Mvote","C"),("Mvote","Nvote"),("Mvote","Svote"),("Mvote","Uvote"),("M","C"),("M","RM"),("M","S"),("M","N"),("M","U"),("LM","RM"),("C","RM"),("C","base"),("RM","base"),("LM","base"),("RM","equal")]:
            l=cohorts.get(lhs,[lhs])
            r=cohorts.get(rhs,[rhs])
            f=np.array([costs[k] for k in l])-np.array([costs[k] for k in r])
            a=np.array([accounts[k]["primary"]["daily"] for k in l])
            b=np.array([accounts[k]["primary"]["daily"] for k in r])
            dif=(a-b).sum(axis=1)-f
            ci={block:interval(a,b,f,block) for block in [5,10,20]}
            cmp[lhs+"-"+rhs]=dict(mean=round(float(dif.mean()),2),wins=int(sum(dif>0)),ci=ci)
        report["years"][year]=dict(accounts=accounts,comparisons=cmp,execution=read(file.replace("long.json","execution.json")))
        print(year,[(k,v["mean"],v["ci"][10]) for k,v in cmp.items()])
    for g,keys in cohorts.items():
        print(g,"spread, wrong, sent, used, fallback",*[round(float(np.mean([s["summary"][k][m] for k in keys])),3)
                  for m in ("net","wrong","sent","used")],sum(v[k].get("fallback",False) for v in pairs.values() for k in keys))
    report["versions"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HOME.glob("*") if p.suffix in (".py",".cjs")}
    blob=json.dumps(report,ensure_ascii=True,allow_nan=False,separators=(",",":"))
    (HOME/"ledger.js").write_text("const evidence7="+blob+";\n",encoding="utf8")
if __name__=="__main__":bundle()
