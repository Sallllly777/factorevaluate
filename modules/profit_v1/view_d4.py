"""Portable result explorer, no asset requests."""

import csv
import json
import zipfile
from pathlib import Path
from shutil import copyfile

from review import main

root = Path("reports/profit_v1")


def data(k):
    with (root / (k + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build():
    main()
    series = {}
    names = []
    for pre in ("", "probe_"):
        for x in data(pre + "daily"):
            if x["arm"] == "Champion":
                names.append(x["signal"])
            series.setdefault(x["arm"], []).append(
                [round(float(x[c]), 8) for c in ["gross_bp", "traded"]]
            )
    template = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>5D.4 · 沪深300收益归因</title><style>
body{margin:0 auto;padding:4vw;max-width:1160px;background:#f7f8f4;color:#193443;font:15px/1.65 system-ui}header{letter-spacing:.15em;font-weight:700;color:#007569}h1{line-height:1.25;font-size:clamp(23px,4vw,38px);margin:12px 0}p{max-width:920px}select{background:white;color:inherit;border:1px solid #a8b9bc;padding:8px;font-size:15px;border-radius:5px;margin:6px}section{background:white;padding:15px;border-radius:9px;margin:15px 0;overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:6px 12px;text-align:right;border-bottom:1px solid #e3e9e9}td:first-child,th:first-child{text-align:left}tr:hover{background:#e7f5f2;cursor:pointer}strong{font-size:18px}svg{min-width:680px;width:100%}small{color:#426570}a{color:#007569}</style>
<header>FACTOR EVOLUTION　 /　 5D.4</header>
<h1>盈利来自哪里？</h1>
<p>动态沪深300 · 36 期 · 696 个信号日 · 历史回放。累计收益和最大回撤以 bp 计。正差额代表超过正式基准。切换费用仅重算扣费，所有组沿用原有持仓。</p>
<label>比较组 <select id="arm"></select></label><label>时段 <select id="windowSelect"><option>全期</option><option>2024—25</option><option>2026</option></select></label><label>每边 <select id="cost"><option>0</option><option selected>5</option><option>10</option></select> bp</label>
<section><strong id="result"></strong><div id="legend"></div><svg id="plot" viewBox="0 0 1020 345"></svg></section>
<p>Champion 为三候选统计加两日分批，Wide_tree 为上轮 LightGBM。LM 与 R 为两条末代路径。own 只用本路径历史，all 使用跨任务历史，vol 叠加总仓位控制，full 为放宽限制的满仓诊断。数字后缀为事后追加的分批天数。</p>
<section><label>结果表 <select id="mode"><option>预定 37 组</option><option>追加 27 组</option></select></label>　<small>点击行可切换曲线</small><table><thead><tr><th>策略</th><th>毛收益</th><th>扣费</th><th>净收益</th><th>对正式基准</th><th>最大回撤</th></tr></thead><tbody id="stats"></tbody></table></section>
<small>四折重置持仓，固定单侧本金，多空模拟。样本已经反复使用，未计借券、冲击及折末清算。教学研究用途。 <a href="pairs.csv">配对差额</a> · <a href="accuracy.csv">预测精度</a> · <a href="probe_pairs.csv">追加对照</a></small>
<script>
const [series,days]=__DATA__, $=id=>document.getElementById(id), all=Object.keys(series);
let fmt=n=>n.toFixed(2);
for(let k of all)$('arm').add(new Option(k,k));$('arm').value='LM_cap_5';$('mode').selectedIndex=1;
function draw(){
 let a=$('arm').value,s=$('windowSelect').selectedIndex,c=+$('cost').value,idx=days.map((d,i)=>i).filter(i=>s==0||(s==1?days[i]<'2026':days[i]>='2026'));
 let m={};for(let k of all){let net=0,peak=0,dd=0,fee=0,arr=[0];for(let i of idx){let [v,t]=series[k][i];fee+=c*t;net+=v-c*t;peak=Math.max(peak,net);dd=Math.max(dd,peak-net);arr.push(net)}m[k]={net,dd,fee,arr}}
 let keys=[...new Set([a,'Champion','Wide_tree'])],vals=keys.flatMap(k=>m[k].arr),lo=Math.min(...vals),hi=Math.max(...vals),y=v=>290-265*(v-lo)/(hi-lo);
 let out='',legend='',colors=['#00816c','#b75723','#4155a3'];for(let i=0;i<=4;i++){let v=lo+i*(hi-lo)/4;out+='<path stroke="#dae4e5" d="M75 '+y(v)+'H1000"/><text x="0" y="'+(y(v)+5)+'">'+Math.round(v)+'</text>'}
 keys.forEach((k,j)=>{legend+='<span style="color:'+colors[j]+'"> ● '+k+'　'+fmt(m[k].net)+'　</span>';out+='<polyline points="'+m[k].arr.map((v,i)=>(75+925*i/idx.length)+','+y(v)).join(' ')+'" fill="none" stroke="'+colors[j]+'" stroke-width="'+(j?1.6:2.4)+'"/>'});
 $('plot').innerHTML=out+'<text x="75" y="322">'+days[idx[0]]+'</text><text x="900" y="322">'+days[idx.at(-1)]+'</text>';$('legend').innerHTML=legend;
 $('result').textContent=a+'　净收益 '+fmt(m[a].net)+'　相对基准 '+fmt(m[a].net-m.Champion.net)+'　最大回撤 '+fmt(m[a].dd);
 $('stats').innerHTML=all.filter(k=>+(/_[235]$/.test(k))==$('mode').selectedIndex).sort((a,b)=>m[b].net-m[a].net).map(k=>{let v=m[k];return '<tr><td>'+k+'</td>'+[v.net+v.fee,v.fee,v.net,v.net-m.Champion.net,v.dd].map(x=>'<td>'+fmt(x)+'</td>').join('')+'</tr>'}).join('');
 for(let tr of $('stats').rows)tr.onclick=()=>{$('arm').value=tr.cells[0].textContent;draw();window.scrollTo(0,0)}
}document.querySelectorAll('select').forEach(x=>x.onchange=draw);draw()</script></html>"""
    (root / "index.html").write_text(
        template.replace("__DATA__", json.dumps([series, names], separators=(",", ":"))),
        encoding="utf8",
    )
    copyfile(Path(__file__).with_name("review.py"), root / "review.py")
    with zipfile.ZipFile(root / "course-review.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.iterdir()):
            if f.suffix in [".html", ".csv", ".json", ".py", ".md"]:
                z.write(f, f.name)


if __name__ == "__main__":
    build()
