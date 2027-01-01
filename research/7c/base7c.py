"""Data and accounting adapter. All histories stay local."""
import sys,contextlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"7b"))
from book import (np,pd,read,save,sha,ROOT,SEEDS,CAP,Window,Panel,rank,weight,metrics,
                  score,cut,old,data,FOLDS)
OUT=ROOT/".local/7c"
OUT.mkdir(exist_ok=True,parents=True)
WINDOWS=FOLDS+[[(2,0,100),(2,102,157),(2,159,206)]]
BAND=.002
def sources():
    x=read(OUT/"reserved.json")
    for k in ("member","ind","vol","star","prices","growth","flags","final"):x[k]=np.asarray(x[k])
    return (*data(),x)

@contextlib.contextmanager
def fees(o):
    orig=old.fees
    if o==3:
        from transfer21 import historical
        old.fees=historical
    try:yield
    finally:old.fees=orig
