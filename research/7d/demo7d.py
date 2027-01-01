"""Offline, deterministic full-loop classroom example. No API, no private data, no trading."""
from run7d import *
from profile7d import describe
from select7d import lock
from argparse import ArgumentParser

def sample(seed):
    rng=np.random.default_rng(seed)
    n,m=244,300
    common=rng.normal(0,.009,(n,1))
    beta=rng.uniform(.5,1.5,(1,m))
    shocks=rng.normal(0,.015,(n,m))
    ret=common*beta+shocks
    raw=30*np.cumprod(1+ret,axis=0)
    def scaled(v):
        return np.round((rank(v)+1)*5000).astype(int)[:n-2]
    scores={k:scaled(rng.normal(size=(n,m))+.35*np.sign((-1)**i)*ret/.02)
            for i,k in enumerate(SEEDS)}
    styles=["size","beta","vol","amount"]
    for key in styles:scores[key]=scaled(rng.normal(size=(n,m)))
    scores["beta"]=scaled(np.broadcast_to(beta,(n,m)))
    scores["rev"]=scaled(-ret)
    return dict(days=[f"simulation-{i:03}" for i in range(n)],symbols=[f"s{i}" for i in range(m)],
        member=np.ones((n,m),bool),ind=np.tile(np.arange(m)%12,(n,1)),vol=np.full((n,m),5e6),
        prices=raw,star=np.zeros(m,bool),growth=raw[2:]/raw[1:-1],flags=np.full((n-2,m),3),
        convert=[[] for _ in range(n-2)],final=np.ones(m,bool),scores=scores,styles=styles,offset=0)

def execute(z):
    assert len(z["days"])==244 and len(z["symbols"])==300
    assert z["growth"].shape==(242,300) and np.isfinite(z["growth"]).all() and z["growth"].min()>0
    assert z["member"].all() and set(SEEDS+z["styles"]+["rev"])<=z["scores"].keys()
    assert np.allclose(z["prices"][2:]/z["prices"][1:-1],z["growth"])
    assert all(np.asarray(a).shape==(242,300) for a in z["scores"].values())
    panel=GenePanel(z)
    tr,rv,test=[GeneWindow([z],[panel],(0,l,r)) for l,r in [(0,100),(102,157),(159,242)]]
    tasks=describe(tr)
    # Blank API receipts force deterministic rule fallbacks. Report R and U only.
    group=lock(tr,rv,tasks,{},0)
    def sim(w):return old.simulate(test.x,w,CAP,band=BAND)[0]
    safe=defence(test)
    b=sim(test.bench)["daily"]
    s=sim(safe)["daily"]
    for a in ("R","U"):
        runs=[]
        for r in group[a]:
            w=portfolio(test,r)
            allocation=plan(sim(w)["daily"],b,s)
            runs.append(round(sim(mix(w,test.bench,safe,allocation))["pnl"],2))
        print(a,"simulated only",runs,"proposals per run",216)
    print("Parent 0 diagnosis",tasks[0]["d"],"proposal",group["R"][0]["rows"][0]["op"])
    return group
if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--seed",type=int,default=704)
    p.add_argument("--panel",type=Path)
    p.add_argument("--example",action="store_true")
    args=p.parse_args()
    if args.panel:
        z=read(args.panel)
        for k in ("member","ind","prices","flags","star","final","growth","vol"):z[k]=np.asarray(z[k])
    else:z=sample(args.seed)
    if args.example:
        assert not args.panel
        save(OUT/"example.json",{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in z.items() if k!="scores"}|
                                {"scores":{k:v.tolist() for k,v in z["scores"].items()}})
    execute(z)
