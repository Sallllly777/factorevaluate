"""Offline viewer for the four-arm ablation. No network assets."""

import json
from pathlib import Path

from dashboard52 import records

OUT = Path("reports/llm_v1/study5c4")


def main():
    table = json.loads((OUT / "report.json").read_bytes())
    rows = records(OUT / "decisions.csv")
    dates = []
    curves = {}
    for x in records(OUT / "daily.csv"):
        if x["arm"] == "Buffer":
            dates.append(x["signal"])
        curves.setdefault(x["arm"], []).append(
            [round(float(x[k]), 10) for k in ("gross_bp", "traded", "after_public_bp")]
        )
    if len(rows) != 96 or len(dates) != 479 or len(curves) != 25:
        raise ValueError("Incomplete report")
    obj = dict(dates=dates, curves=curves, decisions=rows, eff=table["efficiency"], api=table["api"])
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>5C.4 · 沪深300 因子进化</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f6;color:#152f40;font:15px/1.65 system-ui;margin:auto;padding:3vw;max-width:1180px;font-variant-numeric:tabular-nums}
h1{font-size:clamp(24px,4vw,37px);line-height:1.2;margin:10px 0}h2{margin:4px 0 12px;font-size:19px}small,p{color:#4d6671}section{background:#fff;border-radius:12px;padding:20px;margin:16px 0;border:1px solid #dfe6eb;overflow:auto}
a,b{color:#006c65}a{margin-right:14px}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}th,td{border-bottom:1px solid #dde6e8;padding:7px}th:first-child,td:first-child{text-align:left}
select{border:1px solid #9fb4bf;padding:6px;border-radius:5px;background:white;font:inherit;color:inherit;margin:5px 8px 5px 0}
summary{cursor:pointer}svg{width:100%;min-width:660px}text{font:13px system-ui;fill:#426075}
.note{border-left:4px solid #13796c;background:#e4efed;padding:12px 16px}.metrics{display:flex;flex-wrap:wrap;gap:24px}strong{font-size:1.25em;display:block}
</style>
<small>FACTOR EVOLUTION　/　5C.4　/　2026.12.29</small>
<h1>模型和跨代经验能否战胜换仓缓冲？</h1>
<p>沪深300 动态历史成分 · 已见历史样本 · 24 个研究期 · 479 个信号日 · 固定单侧本金多空价差</p>
<div class="note">R 为规则，RM 为规则加经验，L 为模型，LM 为模型加经验。每期共用父本和第一代。第二代比较编辑选择，第三代依据反馈决定是否继续。正式组合只使用审核通过的方案。</div>
<section><h2>组合收益与回撤</h2>
<label>比较 <select id="mode"><option value="deploy">正式部署 · 换仓缓冲</option><option value="trend">正式部署 · 缓冲加趋势</option><option value="second">强制回放 · 第二代</option><option value="final">强制回放 · 最后一代</option><option value="best">强制回放 · 训练优选</option></select></label>
<label>每边费用 <select id="cost"><option value="5">5 bp</option><option value="10">10 bp</option><option value="0">毛收益</option><option value="-1">仅公开规费</option></select></label>
<label>年份 <select id="year"><option value="">全部</option><option>2024</option><option>2025</option></select></label>
<p id="hint"></p><div id="legend"></div><svg id="chart" viewBox="0 0 940 316"></svg>
<table><thead><tr><th>策略</th><th>累计 bp</th><th>比缓冲</th><th>比缓冲加趋势</th><th>最大回撤 bp</th><th>日均成交 / 本金</th></tr></thead><tbody id="pnl"></tbody></table>
<p>曲线重合时以表格为准。按年切换从当年起点计。切换成本仅对原成交重新计费，决策保持不变。未计借券和市场冲击。</p></section>
<section><h2>进化效率</h2>
<label>样本 <select id="gen"><option value="all">全部代次</option><option value="1">第一代</option><option value="2">第二代</option><option value="3">第三代</option></select></label>
<table><thead><tr><th>组别</th><th>实验次数</th><th>不同计划</th><th>胜直接父本</th><th>胜缓冲</th><th>训练合格</th><th>精英</th><th>部署</th></tr></thead><tbody id="eff"></tbody></table>
<p>效率固定按全样本每边 5 bp、逐期独立开仓计算。各组上限 72 次，提前停止可节省试验。多代中同一计划可以在不同时间重复出现。</p>
<h2>逐期决策</h2><select id="period"></select>
<table><thead><tr><th>组别</th><th>父本</th><th>缺陷</th><th>第二代编辑</th><th>部署计划</th><th>相对缓冲 bp</th></tr></thead><tbody id="detail"></tbody></table>
<p>逐期收益按连续持仓计算。回到基准时仍可能有调回费用。缺陷与编辑均使用日志中的原始名称。</p></section>
<p id="bill"></p><a href="actions.csv">子代记录</a><a href="decisions.csv">逐期决策</a><a href="daily.csv">逐日账</a><a href="verified.json">校验与归因</a><a href="report.json">完整统计</a>
<script>
const D=__DATA__,el=id=>document.getElementById(id), arms=['R','RM','L','LM'], colors=['#123b53','#7b8692','#c55628','#7c54ae','#376ad2','#007962','#9d5b48'];
const rows=a=>a.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join(''),fmt=v=>v.toFixed(2);
function draw(){
let mode=el('mode').value,f=+el('cost').value,year=el('year').value,idx=D.dates.map((v,i)=>i).filter(i=>D.dates[i].startsWith(year)),pref={deploy:'',trend:'',second:'Second_',final:'Terminal_',best:'Shadow_'}[mode];
let keys=['Buffer','BufferTrend',...arms.map(k=>pref+k+(mode==='trend'?'_Trend':'')),pref?'First':'B0'];
el('hint').textContent=pref?'忽略正式准入，仅用于诊断结构价值。First 是共同第一代。':'通过审核后，以 25% 的替换比例开始试用。亏损超限可提前退出。';
el('legend').innerHTML=keys.map((k,i)=>'<b style="color:'+colors[i]+'">━ '+k+'</b>').join('　');
let info=[],lines=keys.map(k=>{let s=0,peak=0,dd=0,total=0;let points=idx.map(i=>{let [g,t,n]=D.curves[k][i];s+=f<0?n:g-f*t;peak=Math.max(s,peak);dd=Math.max(dd,peak-s);total+=t;return s});info.push([k,s,dd,total/idx.length]);return points});
el('pnl').innerHTML=rows(info.map(([k,s,d,t])=>[k,fmt(s),fmt(s-info[0][1]),fmt(s-info[1][1]),fmt(d),fmt(t*100)+'%']));
let lo=Math.min(0,...lines.flat()),hi=Math.max(0,...lines.flat()),Y=v=>265-240*(v-lo)/(hi-lo),X=i=>83+793*i/(idx.length-1),svg='';
for(let v of [lo,0,hi])svg+='<path stroke="#dde4e7" d="M75 '+Y(v)+'H925"/><text x="3" y="'+(Y(v)+4)+'">'+fmt(v)+'</text>';
for(let j=0;j<=4;j++){let i=Math.round(j*(idx.length-1)/4);svg+='<text text-anchor="middle" x="'+X(i)+'" y="296">'+D.dates[idx[i]]+'</text>'}
lines.forEach((a,i)=>svg+='<polyline stroke="'+colors[i]+'" stroke-width="1.8" fill="none" points="'+a.map((v,j)=>X(j)+','+Y(v)).join(' ')+'"/>');el('chart').innerHTML=svg;
}
function experience(){let g=el('gen').value;el('eff').innerHTML=rows(arms.map(k=>{let x=g==='all'?D.eff[k]:D.eff[k].generations[g];return [k,x.trials,x.unique,x.win_parent,x.win_buffer,x.admitted,x.elite,x.used]}))}
function detail(){el('detail').innerHTML=rows(D.decisions.filter(x=>x.period===el('period').value).map(x=>[x.arm,x.seed,x.defect,x.second||'无效',x.deploy||'保留基准',fmt(+x.delta)]))}
el('period').innerHTML=D.decisions.filter(x=>x.arm==='R').map(x=>'<option>'+x.period+'</option>').join('');
el('bill').textContent='DeepSeek Flash 48 次调用 · 用量应计 ¥'+D.api.tariff_cny+' · 正式账单待核';
for(let k of ['mode','year','cost'])el(k).onchange=draw;el('gen').onchange=experience;el('period').onchange=detail;draw();experience();detail();
</script></html>"""
    (OUT / "index.html").write_text(
        page.replace("__DATA__", json.dumps(obj, separators=(",", ":")).replace("<", "\\u003c")),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
