import sys
from pathlib import Path
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent/"7c"))
import base7c as prev
from base7c import np,pd,read,save,sha,ROOT,SEEDS,CAP,Panel,rank,metrics,score,cut,old,BAND
from genes import GenePanel,GeneWindow,canonical,uniform
OUT=ROOT/".local/7d"
OUT.mkdir(exist_ok=True,parents=True)
WINDOWS=prev.WINDOWS+[[(i,0,100),(i,102,157),(i,159,242)] for i in (3,4)]
YEARS={"2025":[0],"2026":[1,2],"2021":[3],"2015":[4],"2016":[5]}
def fees(o):return prev.fees(min(o,3))
def sources():
    result=list(prev.sources())
    for y in (2015,2016):
        z=read(OUT/f"reserved{y}.json")
        for k in ("member","ind","vol","star","prices","growth","flags","final"):z[k]=np.asarray(z[k])
        result.append(z)
    return result
