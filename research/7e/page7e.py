"""Build a portable, network-free teaching view. No tickers or raw quotes."""
import json
from pathlib import Path
from statistics import mean
HOME=Path(__file__).resolve().parent
def build(z):
    data={}
    for y,v in z["years"].items():
        scenarios={}
        for m in ("normal","stress"):
            for kind in ("main","cash","fast","fixed","full"):
                table={}
                for a,runs in v["arms"].items():
                    series=[t[kind][m] for t in runs]
                    table[a]={k:[round(t[k],4) for t in series] for k in ["net","fees","dd","residual","fills"]}
                    table[a]["path"]=[round(mean(row),2) for row in zip(*(t["daily"] for t in series))]
                    if kind=="main":table[a]["ci"]=z["summary"][y][m][a].get("ci")
                scenarios[kind+m]=table
        ex={m:{**{a:mean(t["main"][m]["net"] for t in z["extra"][y][a]) for a in ["undo","J"]},
               "passive":z["extra"][y]["passive"][m]["pnl"]} for m in ("normal","stress")}
        trace={arm:[] for arm in "AHD"}
        for arm in trace:
            for o in v["origins"]:
                batch=[]
                for r,t in enumerate(z["decisions"][o][arm]):
                    rows=[]
                    for i,row in enumerate(t["rows"]):
                        c=z["calls"][f'd.{o}.{i}.{r}.{row["source"]}']
                        rows.append(dict(**row,task=z["tasks"][o][i],raw=c["choice"][:2],w=t["weights"][i],fc=t["forecast"]))
                    batch.append(rows)
                trace[arm].append(batch)
        data[y]=dict(table=scenarios,ex=ex,trace=trace,days=[v["days"][0],v["days"][-1],len(v["days"])-2])
    return (HOME/"view.tpl").read_text(encoding="utf8").replace("__DATA__",json.dumps(data,allow_nan=False,separators=(",",":")))
if __name__=="__main__":
    (HOME/"index.html").write_text(build(json.loads((HOME/"ledger.json").read_bytes())),encoding="utf8",newline="\n")
