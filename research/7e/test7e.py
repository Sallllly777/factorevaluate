from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
from verify7e import check,read,HOME,stable
from allocation7e import allocate
from select7e import forecast,route
from api7e import jobs,build
from page7e import build as page
import numpy as np
import pytest

def test_reproduction():
    z=read(HOME/"ledger.json")
    check(z)
    assert not stable(z["summary"])
    assert page(z)==(HOME/"index.html").read_text(encoding="utf8")
    assert len(list(jobs(z["tasks"])))==1092

def test_confidentiality_and_thresholds():
    with pytest.raises(ValueError):build(dict(date="invalid"))
    assert route(dict(d=[0,1,2,.25]))=="A"
    assert route(dict(d=[-.1,1,2,.1]))=="D"
    assert forecast([1]*55)["cap"]==.4
    assert forecast([0]*55)["cap"]==0
    assert forecast([-1]*54+[60])["cap"]==.2

def test_no_future_and_no_leverage():
    a=[.5,.5,0,0]
    b=[0,0,0,1]
    p=[a,b,a,a,b,a,a,a]
    z=allocate(p,[.4]*len(p))
    assert np.array_equal(z[:,3],[0,1,1,1,1,1,1,0])
    for i in range(1,len(p)):
        assert np.array_equal(z[:i],allocate(p[:i],[.4]*i))
    assert np.allclose(z.sum(1),1) and z[0,0]==.2
