"""Build a portable dashboard from aggregate ledgers. No external assets."""

import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path("reports/selection_v1")


def table(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build():
    daily = table("daily")
    labels = {
        "Champion": "三候选统计＋分批",
        "Model": "模型＋自适应（主组）",
        "ModelSplit": "模型＋分批",
        "Adaptive": "本地＋自适应",
        "Repeat": "条件重复",
        "Trial": "固定试仓",
        "Logit": "逻辑回归",
        "Ridge": "岭回归",
        "Neighbors": "近邻",
        "Trees": "LightGBM",
        "Learned": "组合评分",
        "Scale": "动态权重",
        "Instant": "即时执行",
        "WideLearned": "原池＋组合评分",
        "ChampionAdaptive": "原池＋自适应",
        "Wide_tree": "原池＋LightGBM",
        "Wide_trial": "原池＋固定试仓",
        "Wide_ridge": "原池＋岭回归",
        "Wide_logit": "原池＋逻辑回归",
        "Wide_knn": "原池＋近邻",
        "Wide_scale": "原池＋动态权重",
        "Stage": "先试用后恢复",
        "PairOnly": "配对模型单选",
        "LocalOnly": "本地单选",
    }
    check = set(r["arm"] for r in daily)
    if check != set(labels):
        raise ValueError("arms")
    for row in table("summary"):
        if row["sample"] == "all" and row["kind"] == "diagnostic":
            labels[row["arm"]] = "* " + labels[row["arm"]]
    points = {}
    for name in labels:
        x = [d for d in daily if d["arm"] == name]
        points[name] = [
            [d["signal"], d["period"], round(float(d["net_bp"]), 9), round(float(d["traded"]), 10)]
            for d in x
        ]
    meta = {
        s: {
            r["arm"]: [
                int(float(r[k])) for k in ["captured", "positive", "admitted", "errors", "active"]
            ]
            + [round(float(r["loss"]), 2)]
            for r in table("summary")
            if r["sample"] == s and r["arm"] in labels
        }
        for s in ["all", "dev", "late"]
    }
    events = [
        [r["t"], r["response1"], r["response2"], r["slot1"], r["slot2"], r["changed"] == "True"]
        for r in table("permutation")
    ]
    data = json.dumps([labels, points, meta, events], ensure_ascii=False, separators=(",", ":"))
    (ROOT / "index.html").write_text(HTML.replace("DATA_HERE", data), encoding="utf8")
    files = [
        "index.html",
        "daily.csv",
        "summary.csv",
        "pairs.csv",
        "accuracy.csv",
        "permutation.csv",
        "usage.json",
        "review.py",
    ]
    (ROOT / "review.py").write_bytes(Path(__file__).with_name("review.py").read_bytes())
    with zipfile.ZipFile(ROOT / "course-review.zip", "w", zipfile.ZIP_DEFLATED) as z:
        hashes = {}
        for f in files:
            z.write(ROOT / f, f)
            hashes[f] = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
        (ROOT / "sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        z.write(ROOT / "sha256.json", "sha256.json")
    with zipfile.ZipFile(ROOT / "course-review.zip") as z:
        if z.testzip() or any(hashlib.sha256(z.read(k)).hexdigest() != h for k, h in hashes.items()):
            raise ValueError("review package")


HTML = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>沪深300 · 研究策略挑战</title><style>
*{box-sizing:border-box}body{background:#f3f5f4;color:#132e36;font:15px/1.65 system-ui;margin:0 auto;padding:3vw;max-width:1100px}h1{font-size:clamp(24px,4vw,38px);margin:0}h2{font-size:20px}header{color:#097564;letter-spacing:2px;font-weight:bold}main,details{background:white;padding:20px;border:1px solid #d6e0df;border-radius:14px;margin-top:18px}select{background:white;color:#132e36;padding:8px;font:inherit;border-radius:6px;border:1px solid #becbce;margin:5px}article{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:12px;margin:22px 0}b{font-size:23px;display:block}small,footer{color:#52656d}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:6px 10px;border-bottom:1px solid #e6eeed}td:first-child,th:first-child{text-align:left}tr:hover{background:#ebf6f4}summary{cursor:pointer;font-weight:bold}svg{width:100%;display:block}section{overflow:auto}strong{color:#087064}i{font-style:normal;color:#a25116}
</style><header>FACTOR EVOLUTION　 /　 5D.3　 ·　 HS300</header>
<h1>抓到更多盈利候选，组合赚得更多吗？</h1>
36 期 × 3 个名额 · 24 条执行路径。模型通过了全部 6 次预检。交换候选编号后，30 期选中同一对象，实际只改变 1 期的配仓。<br>
<main><label>策略<select id="arm"></select></label><label>对照<select id="ref"></select></label>
<select id="sample" aria-label="时段"><option value="all">全部 696 日</option><option value="dev">2024—2025</option><option value="late">2026 年回看</option></select>
<select id="cost" aria-label="每边成本"><option value="5">每边 5 bp</option><option value="10">每边 10 bp</option><option value="0">费前</option></select>
<article id="stats"></article><strong id="a"></strong>　　 <i id="b"></i>　<small>累计净收益 · bp</small>
<svg id="plot" viewBox="0 0 940 300" role="img" aria-label="逐日累计收益"></svg>
<small id="note"></small></main>
<main><h2>收益与候选捕获</h2><small>* 表示事后诊断。第二、三席候选用 25% 标准试仓判断盈亏。切换费率时仅重算收益与回撤，捕获、错误和损失固定为每边 5 bp。</small><section><table><thead><tr><th>组合</th><th>净收益</th><th>相对对照</th><th>最大回撤</th><th>捕获 / 盈利</th><th>入选数</th><th>错换 / 动用</th><th>错换损失</th></tr></thead><tbody id="rows"></tbody></table></section></main>
<details><summary>模型编号置换记录 · 全期</summary>前两列显示两次响应编号，随后映射回真实候选席位。末列比较模型组与本地自适应组的实际权重。<section><table><thead><tr><th>期次</th><th>编号 A</th><th>编号 B</th><th>席位 A</th><th>席位 B</th><th>一致</th><th>改变配仓</th></tr></thead><tbody id="log"></tbody></table></section></details>
<footer><p>动态沪深300股票池 · 固定单侧本金多空模拟 · 次日开盘，隔日估值 · 各折重置 · 已见样本。趋势覆盖用于除单独换仓缓冲外的各组。未扣借券、冲击、折末清仓与研究费用。</p>每期三席，含公共第一代。调用 78 次，用量应计 ¥0.03072864，实付待核。所有策略均为历史仿真。</footer>
<script>
const [labels,series,meta,events]=DATA_HERE,$=id=>document.getElementById(id),names=Object.keys(labels),fmt=v=>v.toFixed(2),tr=xs=>'<tr>'+xs.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
for(let k of ['arm','ref'])$(k).innerHTML=names.map(n=>'<option value="'+n+'">'+labels[n]+'</option>').join('');
$('arm').value='Model';$('ref').value='Champion';
$('log').innerHTML=events.map(([t,a,b,c,d,x])=>tr([t,a,b,c,d,c===d?'是':'否',x?'是':'否'])).join('');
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
$('rows').innerHTML=names.map(k=>{let [hits,pos,count,err,active,loss]=meta[s][k];return tr([labels[k],fmt(last[k]),fmt(last[k]-last[b]),fmt(dd[k]),hits+'/'+pos,count,err+'/'+active,fmt(loss)])}).join('')
}
document.querySelectorAll('select').forEach(el=>el.onchange=render);render()
</script></html>"""
if __name__ == "__main__":
    build()
