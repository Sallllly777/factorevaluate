"""Synthetic offline interface using archived proposals as fixed test inputs."""
from base7e import *
from demo7d import sample
from profile7d import describe
from select7e import lock,route
from run7e import deploy
import argparse
def execute(z):
    assert len(z["days"])==244 and z["growth"].shape==(242,300)
    assert np.isfinite(z["growth"]).all() and z["growth"].min()>0
    assert z["member"].all() and all(np.asarray(v).shape==(242,300) for v in z["scores"].values())
    assert np.allclose(z["growth"],z["prices"][2:]/z["prices"][1:-1])
    src=[z]*4
    panels=[GenePanel(z)]*4
    o=4
    tr,rv=[GeneWindow(src,panels,w) for w in WINDOWS[o][:2]]
    tasks=describe(tr)
    # Only replay structures. They were not generated on this synthetic dataset.
    calls={k:dict(choice=v["choice"],cost=0) for k,v in read(HOME/"ledger.json")["calls"].items() if k.startswith("d.4.")}
    group=lock(tr,rv,tasks,calls,o)
    group["E"]=[dict(api=0,forecast=dict(cap=0))]*5
    result=deploy(src,panels,[None]*4+[group],"2015",[o],None,None,None)
    return dict(d=sum(route(t)=="D" for t in tasks),paths={a:[dict(normal=r["fixed"]["normal"]["net"],stress=r["fixed"]["stress"]["net"],fees=r["fixed"]["stress"]["fees"]) for r in seq] for a,seq in result["arms"].items()},rows=group["H"][0]["rows"],forecast=group["H"][0]["forecast"])

def load_panel(path):
    if path.stat().st_size>64*1024**2:raise ValueError("panel too large")
    z=read(path)
    for k in ("member","ind","prices","flags","star","final","growth","vol"):z[k]=np.asarray(z[k])
    return z

def show(result):
    print("Synthetic classroom panel. Fixed proposal fixtures, no API. D assignments:",result["d"])
    for a,runs in result["paths"].items():print(a,"stress",[round(r["stress"]) for r in runs])
    print("First H decision:",result["rows"][0])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=705)
    p.add_argument("--panel",type=Path)
    args=p.parse_args()
    show(execute(load_panel(args.panel) if args.panel else sample(args.seed)))
