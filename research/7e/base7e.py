"""7E dependency boundary. Never overwrite frozen ledgers."""
import sys
from pathlib import Path
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent/"7d"))
import common as v7d
from common import (np,pd,old,read,sha,save,ROOT,BAND,SEEDS,CAP,GeneWindow,GenePanel,cut,rank,metrics,score)
OUT=ROOT/".local/7e"
OUT.mkdir(parents=True,exist_ok=True)
WINDOWS=v7d.WINDOWS+[[(i,0,100),(i,102,157),(i,159,end)] for i,end in [(5,236),(6,243)]]
YEARS={**v7d.YEARS,"2013":[6],"2014":[7]}
fees=v7d.fees
def sources():
    result=list(v7d.sources())
    for y in (2013,2014):
        z=read(OUT/f"reserved{y}.json")
        for k in ("member","ind","vol","star","prices","growth","flags","final"):z[k]=np.asarray(z[k])
        result.append(z)
    return result
