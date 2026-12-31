"""Build a portable dashboard from aggregate ledgers. No external assets."""

import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path("reports/paths_v1")


def table(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build():
    daily = table("daily")
    decisions = table("decisions")
    daily.extend(r for r in table("matched/daily") if r["arm"].startswith("Recycle"))
    decisions.extend(r for r in table("matched/decisions") if r["arm"].startswith("Recycle"))
    arms = {
        "LLM": "模型路径",
        "Example": "固定示例编号",
        "Value": "价值预测",
        "Diverse": "结构去重",
        "Plain": "基础路径",
        "WideFixed": "三候选固定",
        "Recycle": "三候选改派（事后）",
        "WideE": "三候选统计",
        "Fixed": "5D.1 固定",
        "Buffer": "单独缓冲",
        "BufferTrend": "缓冲加趋势",
        "Mix_R_Trend": "规则精英",
        "Mix_RM_Trend": "规则经验精英",
        "Mix_LM_Trend": "模型经验精英",
        "Terminal_R_Trend": "强制规则末代",
        "Terminal_RM_Trend": "强制规则经验末代",
        "Terminal_LM_Trend": "强制模型末代",
    }
    labels = {k + ext: v + desc for k, v in arms.items() for ext, desc in [("_X", " · 分批"), ("", "")]}
    if len(daily) != len(labels) * 696:
        raise ValueError("paths")
    points = {}
    for name in labels:
        x = [d for d in daily if d["arm"] == name]
        points[name] = [
            [d["signal"], d["period"], round(float(d["net_bp"]), 9), round(float(d["traded"]), 10)]
            for d in x
        ]
    meta = {
        k: [
            [int(r[t]) for t in ["count", "error", "old", "reuse_error"]]
            + [round(float(r["loss"]), 6), round(float(r["reuse_loss"]), 6)]
            for r in decisions
            if r["arm"] == k
        ]
        for k in labels
    }
    events = [
        [
            r["period"],
            int(float(r["route_id"])) if r["route_id"] else "回退",
            r["action"],
            r["reason2"] or "直接",
            r["reason3"] or "直接",
            r["explored"],
        ]
        for r in table("routes")
        if r["mode"] == "LLM"
    ]
    data = json.dumps([labels, points, meta, events], ensure_ascii=False, separators=(",", ":"))
    (ROOT / "index.html").write_text(HTML.replace("DATA_HERE", data), encoding="utf8")
    files = [
        "index.html",
        "summary.csv",
        "efficiency.csv",
        "pairs.csv",
        "daily.csv",
        "attribution/funnel.csv",
        "matched/pairs.csv",
        "matched/daily.csv",
    ]
    with zipfile.ZipFile(ROOT / "course-review.zip", "w", zipfile.ZIP_DEFLATED) as z:
        hashes = {}
        for f in files:
            z.write(ROOT / f, f)
            hashes[f] = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
        z.writestr("sha256.json", json.dumps(hashes, indent=2))
    with zipfile.ZipFile(ROOT / "course-review.zip") as z:
        if z.testzip() or any(hashlib.sha256(z.read(k)).hexdigest() != h for k, h in hashes.items()):
            raise ValueError("review package")


HTML = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>沪深300 · 研究策略挑战</title><style>
*{box-sizing:border-box}body{background:#f3f5f4;color:#132e36;font:15px/1.65 system-ui;margin:0 auto;padding:3vw;max-width:1100px}h1{font-size:clamp(24px,4vw,38px);margin:0}h2{font-size:20px}header{color:#097564;letter-spacing:2px;font-weight:bold}main,details{background:white;padding:20px;border:1px solid #d6e0df;border-radius:14px;margin-top:18px}select{background:white;color:#132e36;padding:8px;font:inherit;border-radius:6px;border:1px solid #becbce;margin:5px}article{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:12px;margin:22px 0}b{font-size:23px;display:block}small,footer{color:#52656d}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:6px 10px;border-bottom:1px solid #e6eeed}td:first-child,th:first-child{text-align:left}tr:hover{background:#ebf6f4}summary{cursor:pointer;font-weight:bold}svg{width:100%;display:block}section{overflow:auto}strong{color:#087064}i{font-style:normal;color:#a25116}
</style><header>FACTOR EVOLUTION　 /　 5D.2　 ·　 HS300</header>
<h1>研究路径和交易成本分别贡献了多少？</h1>
每组 36 期，每期 3 个名额。第二批 35 次合规响应都与示例编号相同。固定示例组是为核对这一现象增加的事后诊断。分批组仅改变目标仓位的执行节奏。<br>
<main><label>策略<select id="arm"></select></label><label>对照<select id="ref"></select></label>
<select id="sample" aria-label="时段"><option value="all">全部 696 日</option><option value="dev">2024—2025</option><option value="late">2026 年回看</option></select>
<select id="cost" aria-label="每边成本"><option value="5">每边 5 bp</option><option value="10">每边 10 bp</option><option value="0">费前</option></select>
<article id="stats"></article><strong id="a"></strong>　　 <i id="b"></i>　<small>累计净收益 · bp</small>
<svg id="plot" viewBox="0 0 940 300" role="img" aria-label="逐日累计收益"></svg>
<small id="note"></small></main>
<main><h2>逐组核对</h2><small>收益、回撤和损失以 bp 计。错误期数除以实际使用期数，两类损失有重叠。错误判定固定用每边 5 bp。</small><section><table><thead><tr><th>组合</th><th>净收益</th><th>相对对照</th><th>最大回撤</th><th>错换</th><th>错换损失</th><th>错用旧代</th><th>旧代损失</th></tr></thead><tbody id="rows"></tbody></table></section></main>
<details open><summary>模型路径记录 · 全期</summary>直接表示按请求的编号执行，cooldown 表示最近三期已有该结构，invalid 表示违反结构限制。回退期两步均由规则完成。<section><table><thead><tr><th>期次</th><th>编号</th><th>分支</th><th>第二席</th><th>第三席</th><th>根因子数</th></tr></thead><tbody id="log"></tbody></table></section></details>
<footer><p>动态沪深300股票池 · 固定单侧本金多空模拟 · 次日开盘，隔日估值 · 各折重置 · 已见样本。趋势覆盖用于除单独换仓缓冲外的各组。未扣借券、冲击、折末清仓与研究费用。</p>两批累计 72 次调用，应计 ¥0.03503260，实付待核。首批 36 次全部回退，单列在技术记录中。强制末代仅作诊断。</footer>
<script>
const [labels,series,meta,events]=DATA_HERE,$=id=>document.getElementById(id),names=Object.keys(labels),fmt=v=>v.toFixed(2),tr=xs=>'<tr>'+xs.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
for(let k of ['arm','ref'])$(k).innerHTML=names.map(n=>'<option value="'+n+'">'+labels[n]+'</option>').join('');
$('arm').value='LLM_X';$('ref').value='WideFixed_X';
$('log').innerHTML=events.map(([t,n,a,b,c,d])=>tr([t,n,a==='continue'?'继续':'切换',n==='回退'?'规则':b,n==='回退'?'规则':c,d])).join('');
function render(){
let a=$('arm').value,b=$('ref').value,s=$('sample').value,c=Number($('cost').value);
let keep=(i,n)=>s==='all'||(s==='late')===(i>=n),paths={},last={},dd={},periods={};
for(let k of names){let sum=0,top=0,loss=0;periods[k]={};paths[k]=series[k].filter((_,i)=>keep(i,479)).map(([date,t,net,turn])=>{let d=net+(5-c)*turn;sum+=d;periods[k][t]=(periods[k][t]||0)+d;top=Math.max(top,sum);loss=Math.max(loss,top-sum);return sum});last[k]=sum;dd[k]=loss}
let diff=last[a]-last[b],by=Object.keys(periods[a]).map(t=>periods[a][t]-periods[b][t]);
$('stats').innerHTML=[['策略净收益',last[a]],['对照净收益',last[b]],['差额',diff],['去最佳期差额',diff-Math.max(...by)],['策略最大回撤',dd[a]]].map(([n,v])=>'<div>'+n+'<b>'+fmt(v)+'</b></div>').join('');
$('a').textContent='━ '+labels[a];$('b').textContent='┄ '+labels[b];
let lo=Math.min(0,...paths[a],...paths[b]),hi=Math.max(0,...paths[a],...paths[b]),y=v=>255-(v-lo)*230/(hi-lo||1),line=(k,col,dash)=>'<polyline stroke="'+col+'" stroke-width="2.5" stroke-dasharray="'+dash+'" fill="none" points="'+paths[k].map((v,i)=>(70+i*848/(paths[k].length-1))+','+y(v)).join(' ')+'"/>';
let dates=series[a].filter((_,i)=>keep(i,479));
$('plot').innerHTML=Array.from({length:5},(_,i)=>{let v=lo+(hi-lo)*i/4;return '<path stroke="#d4dede" d="M70 '+y(v)+'h848"/><text x="2" y="'+(y(v)+4)+'">'+Math.round(v)+'</text><text text-anchor="middle" x="'+(70+207*i)+'" y="285">'+dates[Math.round(i*(dates.length-1)/4)][0].slice(0,7)+'</text>'}).join('')+line(a,'#087064','none')+line(b,'#bb631c','6 5');
$('note').textContent=by.filter(v=>v>1e-6).length+' 胜 / '+by.filter(v=>v< -1e-6).length+' 负，共 '+by.length+' 期。'+(paths[a].every((v,i)=>Math.abs(v-paths[b][i])<1e-6)?'两条路径完全重合。':'');
$('rows').innerHTML=names.map(k=>{let m=meta[k].filter((_,i)=>keep(i,24)),sum=j=>m.reduce((p,r)=>p+r[j],0),rate=j=>sum(j)?sum(j+1)+'/'+m.filter(r=>r[j]>0).length:'—';return tr([labels[k],fmt(last[k]),fmt(last[k]-last[b]),fmt(dd[k]),rate(0),fmt(sum(4)),rate(2),fmt(sum(5))])}).join('')
}
document.querySelectorAll('select').forEach(el=>el.onchange=render);render()
</script></html>"""
if __name__ == "__main__":
    build()
