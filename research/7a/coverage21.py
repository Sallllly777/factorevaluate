"""Local fallback inventory only. Never score 2021 with today's constituents."""
import csv,json,sys
from pathlib import Path
from screen import ROOT,OUT
BASE=ROOT.parent/"factor_evolution/.local"
sys.path.insert(0,str(BASE/"recovery_v1/deps"))
import h5py
import numpy as np

def inventory():
    with (BASE/"bao-2022/supplement/members/2022-01-04.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    assert {r["updateDate"] for r in rows}=={"2021-11-15"}
    old={r["code"].upper().replace(".","") for r in rows}
    event=json.loads((ROOT/"contracts/hs300_events.json").read_bytes())["events"][0]
    assert set(event["remove"])<=old and not old.intersection(event["add"])
    new=(old-set(event["remove"]))|set(event["add"])
    assert len(old)==len(new)==300
    calendar=set()
    coverage={}
    with h5py.File(BASE/"llm_v1/holdout26/stocks.h5","r") as h:
        for name in sorted(old|new):
            key=name[2:]+(".XSHG" if name.startswith("SH") else ".XSHE")
            if key not in h:
                coverage[name]=set()
                continue
            assert isinstance(h.get(key,getlink=True),h5py.HardLink)
            ds=h[key]
            assert isinstance(ds,h5py.Dataset) and not ds.is_virtual and not ds.external
            d=ds["datetime"]//1000000
            ok=(d>=20210101)&(d<=20211231)
            coverage[name]=set(d[ok].tolist())
            calendar.update(coverage[name])
    assert len(calendar)==243
    gaps=sum(day not in coverage[s] for day in calendar if day>=20211115
             for s in (old if day<20211213 else new))
    result=dict(index_days=len(calendar),source_version="2021-11-15",corrected_from="2021-12-13",
                available_tables=sum(bool(d) for d in coverage.values()),union=len(old|new),
                recent_sessions=sum(d>=20211115 for d in calendar),missing_recent_rows=gaps,
                ready=False,missing=["earlier verified historical constituents","industry and turn","ST and suspension audit"])
    print(result)
    (OUT/"coverage21.json").write_text(json.dumps(result))
if __name__=="__main__":
    inventory()
