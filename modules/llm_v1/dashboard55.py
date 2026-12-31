"""Offline, compact 5C.3c comparison; all curves use executed turnover."""

import json
from pathlib import Path

from dashboard52 import records

OUT = Path("reports/llm_v1/study53c")


def main():
    days = []
    curves = {}
    keys = {
        "B0",
        "Risk",
        "Vol",
        "DD",
        "StaticTrain",
        "Static75",
        "G0",
        "G1",
        "G2_four",
        "G3_four",
        "G2_joint",
        "G2_half",
        "Previous",
        "StrongOnly",
        "Diverse",
        "R2a_Dyn",
        "R2aRisk",
        "Buffer",
        "Trend",
        "BufferTrend",
        "BufferRisk",
        "G2Cap",
        "G3Cap",
        "Fixed25",
        "SeedCap",
        "Matched",
        "Strict",
    }
    for filename in ("daily", "supplement_daily", "confirmation_daily"):
        for r in records(OUT / (filename + ".csv")):
            k = r["arm"]
            if k not in keys or (k in ("B0", "G1") and filename != "daily"):
                continue
            if k == "B0":
                days.append(r["signal"])
            curves.setdefault(k, []).append(
                [round(float(r[x]), 10) for x in ("gross_bp", "traded", "after_public_bp")]
            )
    if set(curves) != keys or not all(len(v) == 479 for v in curves.values()):
        raise ValueError("Series mismatch")
    data = json.dumps(dict(days=days, curves=curves), separators=(",", ":"))
    html = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CN02 进化与基准组合风险 · 5C.3 第三轮</title>
<style>body{background:#f0f4f4;color:#142f3e;font:15px/1.65 system-ui;margin:auto;padding:4vw;max-width:1100px;font-variant-numeric:tabular-nums}h1{font-size:clamp(24px,4vw,36px);margin:4px 0}h2{font-size:19px}small,p{color:#455f6c}section{background:white;border:1px solid #d4e2e4;padding:18px;border-radius:14px;margin:16px 0;overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:8px 6px;border-bottom:1px solid #dde5e7;text-align:right}td:first-child,th:first-child{text-align:left}select{font:inherit;padding:6px;background:white;margin:5px;border-radius:4px;color:#1a4156}svg{width:100%;min-width:620px}text{font:13px system-ui;fill:#475f6a}a,b{color:#007867}.info{padding:14px 18px;border-left:4px solid #027e6f;background:#e0efea}</style>
<small>FACTOR EVOLUTION　/　5C.3　第三轮　/　2026.12.29</small>
<h1>CN02 的三代进化与组合风险</h1>
<p>沪深300 历史成分　·　2024—2025 年　·　479 个信号日　·　固定单侧本金　·　累计 bp</p>
<div class="info">主实验中，四风格中性化消除了暴露超限，但未通过训练收益门槛。下方可对照强制使用因子和通过审核才替换的差异。</div>
<section>
<label>比较 <select id="which"><option value="0">基准风险管理</option><option value="1">CN02 各代强制回放</option><option value="2">三种修复方法</option><option value="3">父本分配</option><option value="4">换仓缓冲与趋势 · 补充</option><option value="5">持仓层限额 · 补充</option><option value="6">经过复核的替换 · 补充</option></select></label>
<label>成本 <select id="fee"><option value="5">每边 5 bp</option><option value="10">每边 10 bp</option><option value="-1">仅公开规费</option><option value="0">毛收益</option></select></label>
<label>时段 <select id="year"><option value="">全部</option><option>2024</option><option>2025</option></select></label>
<p id="hint"></p><div id="labels"></div><svg viewBox="0 0 950 305" id="chart"></svg>
<table><thead><tr><th>方案</th><th>累计 bp</th><th>相对 B0</th><th>最大回撤 bp</th><th>日均成交额 / 本金</th></tr></thead><tbody id="rows"></tbody></table>
<p>切换成本只重算费用，沿用原 5 bp 决策和成交。按年查看时从当年起点重算。未计借券和市场冲击。</p></section>
<section><h2>原来 11 期的风险修复</h2>
<table><tr><th>结构</th><th>风险通过</th><th>训练日均比 B0</th><th>逐期独立比 B0</th></tr>
<tr><td>第一代 · 除以波动率</td><td>0 / 11</td><td>+1.314 bp</td><td>−591.75 bp</td></tr>
<tr><td>第二代 · 四风格</td><td>11 / 11</td><td>−0.753 bp</td><td>−242.45 bp</td></tr>
<tr><td>第三代 · 加五日衰减</td><td>11 / 11</td><td>−1.080 bp</td><td>−185.07 bp</td></tr></table>
<p>固定 5 bp，逐期从空仓启动。下列链接保留原始数值。所有结果使用曾参与开发的数据。</p>
<a href="cases.csv">逐期风险与表现</a>　<a href="decisions.csv">父本与决策</a>　<a href="risk.csv">风险仓位</a>　<a href="confirmation.csv">补充审核</a>　<a href="verification.json">费用分解</a></section>
<script>
const D=PAYLOAD, el=id=>document.getElementById(id), colors=['#14334b','#008c76','#c05923','#7458a7','#437dba','#8c634f'];
const panels=[
[['Static75','固定 75%'],['StaticTrain','训练期均值'],['DD','回撤控制'],['Vol','波动控制'],['Risk','两者联用']],
[['G0','原始 CN02'],['G1','波动率调整'],['G2_four','四风格中性化'],['G3_four','再加五日衰减']],
[['G1','第一代'],['G2_joint','两风格'],['G2_half','半中性化'],['G2_four','四风格']],
[['Previous','上轮父本'],['StrongOnly','仅强父本'],['Diverse','分散及冷却']],
[['Buffer','换仓缓冲'],['Trend','趋势降仓'],['BufferTrend','缓冲加趋势'],['BufferRisk','缓冲加联控']],
[['SeedCap','同限额父本'],['Fixed25','固定 25%'],['G2Cap','持仓限额'],['G3Cap','限额缓慢恢复']],
[['Matched','同预算比较'],['Strict','再要求胜原父本']]];
const hints=['主实验。训练期均值在每折开始时确定。两者联用按回撤和波动率给出的较低仓位执行。','强制参与的模拟不代表正式部署。第二代和第三代在正式审核下均未获准替换。','第二代三分支。两风格控制波动率和流动性，四风格再加入规模与 Beta。','用于测试分配机制的强制模拟。无可用父本时保留 B0。','看到主实验结果后追加。缓冲沿用模块四 5 个百分位退出带。','仅测持仓修复效果，未经过部署审批。','两组都经过三段审核。同预算组 5 次替换，严格组 1 次替换。'];
function draw(){
let k=+el('which').value,f=+el('fee').value,y=el('year').value,idx=D.days.map((d,i)=>i).filter(i=>D.days[i].startsWith(y)), keys=[['B0','B0'],...panels[k]],totals=[];
el('hint').textContent=hints[k];el('labels').innerHTML=keys.map(([a,s],i)=>'<b style="color:'+colors[i]+'">━ '+s+'</b>').join('　');
let paths=keys.map(([a,s])=>{let v=0,p=0,dd=0,t=0;let points=idx.map(i=>{let [g,u,n]=D.curves[a][i];v+=f<0?n:g-u*f;t+=u;p=Math.max(v,p);dd=Math.max(dd,p-v);return v});totals.push([s,v,dd,t/idx.length]);return points});
el('rows').innerHTML=totals.map(([s,v,d,t])=>'<tr><td>'+s+'</td><td>'+v.toFixed(2)+'</td><td>'+(v-totals[0][1]).toFixed(2)+'</td><td>'+d.toFixed(2)+'</td><td>'+(t*100).toFixed(2)+'%</td></tr>').join('');
let lo=Math.min(0,...paths.flat()),hi=Math.max(0,...paths.flat()),Y=v=>261-239*(v-lo)/(hi-lo),X=i=>79+811*i/(idx.length-1),g='';
for(let v of [lo,0,hi])g+='<path stroke="#dae3e7" d="M72 '+Y(v)+'H915"/><text x="2" y="'+(Y(v)+5)+'">'+v.toFixed(0)+'</text>';
for(let j=0;j<=4;j++){let i=Math.round(j*(idx.length-1)/4);g+='<text text-anchor="middle" x="'+X(i)+'" y="293">'+D.days[idx[i]]+'</text>'}
paths.forEach((a,i)=>g+='<polyline stroke="'+colors[i]+'" stroke-width="1.9" fill="none" points="'+a.map((v,j)=>X(j)+','+Y(v)).join(' ')+'"/>');el('chart').innerHTML=g;
}
for(let k of ['which','fee','year'])el(k).onchange=draw;draw();
</script></html>"""
    (OUT / "index.html").write_text(html.replace("PAYLOAD", data), encoding="utf8")


if __name__ == "__main__":
    main()
