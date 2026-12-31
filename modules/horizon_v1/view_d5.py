"""Offline course review dashboard."""

import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

from review55 import base, read, verify


def build():
    verify()
    focus = [
        "lm_season_flat",
        "champ_season_flat",
        "value_season_flat_sleeve",
        "g3_season_flat_sleeve",
        "Value_both_cohort",
        "Value",
        "Edit",
        "Champion",
        "LM",
        "Base",
    ]
    series = {a: [] for a in focus}
    days = []
    for x in read("daily"):
        if x["arm"] in series:
            series[x["arm"]].append([float(x["gross_bp"]), float(x["traded"])])
        if x["arm"] == "LM":
            days.append(x["signal"])
    data = json.dumps(
        [days, series, [a["season"] == "True" for a in read("switches")]], separators=(",", ":")
    )
    html = """<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>5D.5 · 年度盈亏与风险控制</title>
<style>body{font:15px/1.7 system-ui;color:#142e40;background:#f5f5ef;margin:auto;max-width:1120px;padding:4vw}header{letter-spacing:.18em;color:#076858;font-weight:bold}h1{font-size:clamp(23px,4vw,38px);margin:.3em 0}section{background:#fff;padding:18px;border-radius:10px;margin:12px 0;overflow:auto}svg{width:100%;min-width:740px}select{padding:8px;font:inherit;border:1px solid #b8c3c1;border-radius:5px;margin:5px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #e1e8e6;padding:7px}td:first-child,th:first-child{text-align:left}tr:hover{background:#f0f5f4}a{color:#086653}small{color:#536570}</style>
<header>FACTOR EVOLUTION　 /　 5D.5</header><h1>年度盈亏与空仓时机</h1>
<p>沪深300 历史重放 · 696 个信号日 · 单侧固定本金多空 · 单位 bp。灰色区间表示底仓最近 120 个已结算信号日净收益为负。查看旧基准和预定主组时，阴影仅作时间参照。</p>
<label>策略<select id="arm"></select></label><label>时段<select id="period"><option>全期</option><option>2024</option><option>2025</option><option>2026</option></select></label><label>每边费用<select id="rate"><option>0</option><option selected>5</option><option>10</option></select> bp</label>
<section><b id="info"></b><div id="legend"></div><svg id="chart" viewBox="0 0 1010 340"></svg></section>
<section><table><thead><tr><th>代表组</th><th>净收益</th><th>对 LM</th><th>最大回撤</th><th>交易费用</th><th>剔除最佳日</th></tr></thead><tbody id="body"></tbody></table></section>
<p>主组使用结构改造、相对收益分配、行业与 Beta 控制及自主到期。暂停建仓方案属于追加分析。每边 0 或 10 bp 仅调整日账费用，沿用 5 bp 下的决策。2026 年止于 11 月 30 日估值。样本已反复使用，未计借券、冲击与折末清仓。</p>
<a href="summary.csv">146 组全表</a> · <a href="pairs.csv">配对差额</a> · <a href="sensitivity.csv">窗口敏感性</a> · <a href="sectors25.csv">行业损益</a> · <a href="forecast.csv">预测</a>
<script>
const [days,data,stop]=__DATA__,names=['LM ＋ 暂停建仓','统计 ＋ 暂停建仓','改造＋预测＋独立到期＋暂停','改造＋独立到期＋暂停','预定主组','改造＋预测','第三代改造','统计五日基准','LM 五日基准','缓冲趋势底仓'],keys=Object.keys(data),$=id=>document.getElementById(id),label=k=>names[keys.indexOf(k)],fmt=x=>x.toFixed(2);
keys.forEach(k=>$('arm').add(new Option(label(k),k)));$('arm').value=keys[0];
function draw(){
let a=$('arm').value,f=+$('rate').value,year=$('period').value,idx=days.map((x,i)=>i).filter(i=>year=='全期'||days[i].startsWith(year)),m={};
for(let k of keys){let net=0,hi=0,fee=0,dd=0,best=-Infinity,curve=[0];for(let i of idx){let [g,v]=data[k][i],p=g-f*v;fee+=f*v;net+=p;hi=Math.max(hi,net);dd=Math.max(dd,hi-net);best=Math.max(best,p);curve.push(net)}m[k]={net,dd,fee,best,curve}}
let lines=[...new Set([a,'LM','Champion'])],vs=lines.flatMap(k=>m[k].curve),mx=Math.max(...vs),mn=Math.min(...vs),Y=x=>285-260*(x-mn)/Math.max(1,mx-mn),X=i=>74+917*i/idx.length,out='',legend='',colors=['#087864','#bf6024','#555ba5'];
idx.forEach((d,j)=>{if(stop[d])out+='<rect x="'+X(j)+'" width="'+(X(1)-X(0)+.4)+'" y="8" height="283" fill="#e8ebea"/>'});
for(let i=0;i<=4;i++){let t=mn+(mx-mn)*i/4;out+='<path stroke="#cdd5d3" d="M74 '+Y(t)+'H995"/><text x="0" y="'+(Y(t)+5)+'">'+Math.round(t)+'</text>'}
lines.forEach((k,j)=>{legend+='<span style="color:'+colors[j]+'"> ● '+label(k)+' '+fmt(m[k].net)+'　</span>';out+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="'+(j?1.4:2.6)+'" points="'+m[k].curve.map((t,i)=>X(i)+','+Y(t)).join(' ')+'"/>'});
$('info').textContent='净收益 '+fmt(m[a].net)+'　最大回撤 '+fmt(m[a].dd)+'　基准暂停信号 '+idx.filter(i=>stop[i]).length+' 日';$('legend').innerHTML=legend;$('chart').innerHTML=out+'<text x="74" y="318">'+days[idx[0]]+'</text><text x="897" y="318">'+days[idx.at(-1)]+'</text>';
$('body').innerHTML=keys.map(k=>{let w=m[k];return '<tr><td>'+label(k)+'</td>'+[w.net,w.net-m.LM.net,w.dd,w.fee,w.net-w.best].map(v=>'<td>'+fmt(v)+'</td>').join('')+'</tr>'}).join('')
}document.querySelectorAll('select').forEach(x=>x.onchange=draw);draw()</script></html>"""
    (base / "index.html").write_text(html.replace("__DATA__", data), encoding="utf8")
    copyfile(Path(__file__).with_name("review55.py"), base / "review55.py")
    with ZipFile(base / "course-review.zip", "w", compression=ZIP_DEFLATED) as z:
        for f in sorted(base.iterdir()):
            if f.suffix in (".html", ".csv", ".json", ".py", ".md"):
                z.write(f, f.name)


if __name__ == "__main__":
    build()
