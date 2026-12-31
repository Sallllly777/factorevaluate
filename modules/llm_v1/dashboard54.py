"""Self-contained comparison dashboard. Local CSVs only."""

import json
from pathlib import Path

from dashboard52 import records

OUT = Path("reports/llm_v1/study53b")


def main():
    d = {}
    dates = []
    for r in records(OUT / "daily.csv"):
        if r["arm"] == "B0":
            dates.append(r["signal"])
        d.setdefault(r["arm"], []).append(
            [round(float(r[k]), 9) for k in ("gross_bp", "traded", "after_public_bp")]
        )
    edits = records(OUT / "edits.csv")
    obj = dict(days=dates, curves=d, labels=records(OUT / "decisions.csv"), edits=edits)
    assert len(d) == 28 and len(dates) == 479 and len(edits) == 96
    page = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>沪深300 · 结构与权重实验</title>
<style>body{font:15px/1.6 system-ui;color:#142f40;background:#f2f5f7;margin:4vw auto;padding:0 4vw;max-width:1060px;font-variant-numeric:tabular-nums}
h1{font-size:clamp(24px,4vw,39px);margin:.25em 0}small,p{color:#516676}section{background:white;border:1px solid #dce5ea;border-radius:16px;padding:2vw;margin:16px 0;overflow:auto}
select{font:inherit;color:inherit;padding:7px;margin:4px;border-radius:7px;background:white;border:1px solid #bbcbd3}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #e8eff3;padding:7px}th:first-child,td:first-child{text-align:left}svg{min-width:590px;width:100%}text{font:13px system-ui;fill:#617682}b{color:#087565}h2{margin:6px 0;font-size:20px}summary{cursor:pointer}a{color:#185d81}</style>
<small>FACTOR EVOLUTION　/　5C.3 · 第二轮　/　2026.12.29</small>
<h1>结构改造与替换损失</h1>
<p>沪深300 历史成分 · 2024–2025 · 479 个信号日 · 固定本金多空价差累计 bp · 已见历史样本</p>
<label>对照组 <select id="group"><option>PoolKeep</option><option>R1</option><option>R2a</option><option>Rule</option><option>Old</option><option>New</option><option>Fix</option><option>结构强制回放</option></select></label>
<label>模拟费用 <select id="fee"><option value="5">每边 5 bp</option><option value="10">每边 10 bp</option><option value="0">毛收益</option><option value="-1">只扣公开规费</option></select></label>
<section><h2>累计收益与基准差额</h2><div id="lines"></div><svg viewBox="0 0 940 300" id="chart"></svg>
<p id="note"></p><table id="tbl"></table><small>负增量只计发生替换的时期。其他期间的持仓延续与调回费用也进入累计收益。强制回放不参与正式决策。</small></section>
<section><h2>结构是否真正进入组合</h2><table id="ed"></table><p>Rule 为五日线性衰减。Old 沿用轮换父本，New 按训练表现换父本，Fix 在 New 上加入组合缺陷。末列仅统计逐期独立模拟时击败自身父本的次数。</p>
<details><summary>查看逐期记录 · 固定 5 bp 口径</summary><table id="cases"></table></details></section>
<p>每边成交成本为情景，未计融券与冲击。模型应计 ¥0.03131988，实扣待核。<a href="daily.csv">日账</a>　<a href="weights.csv">权重</a>　<a href="edits.csv">编辑</a>　<a href="report.json">完整统计</a></p>
<script>
const D=__PAYLOAD__, $=id=>document.getElementById(id), fmt=x=>x.toFixed(2), colors=['#162e49','#b55524','#777fb4','#008772','#ae4668','#689339','#2880b4'];
const table=(h,rows)=>'<tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
function draw(){
let g=$('group').value, fee=+$('fee').value, shadow=g==='结构强制回放', keys=shadow?['B0','Seed_old','Seed_new','Shadow_Rule','Shadow_Old','Shadow_New','Shadow_Fix']:['B0',g,g+'_25',g+'_Dyn'];
let tags=shadow?['B0','原父本','新父本','规则','旧父本编辑','新父本编辑','附诊断编辑']:['B0','全额替换','固定 25%','动态权重'];
let curves=keys.map(k=>{let s=0;return D.curves[k].map(([x,t,p])=>s+=fee<0?p:x-fee*t)});
let lo=Math.min(0,...curves.flat()),hi=Math.max(0,...curves.flat()),Y=v=>260-236*(v-lo)/(hi-lo),X=j=>75+j*835/478;
let svg='';
for(let v of [lo,0,hi])svg+='<path stroke="#d8e1e8" d="M70 '+Y(v)+'H920"/><text x="3" y="'+(Y(v)+4)+'">'+Math.round(v)+'</text>';
[0,119,239,359,478].forEach(j=>svg+='<text text-anchor="middle" x="'+X(j)+'" y="285">'+D.days[j]+'</text>');
curves.forEach((a,i)=>svg+='<polyline stroke="'+colors[i]+'" stroke-width="2" fill="none" points="'+a.map((v,j)=>X(j)+','+Y(v)).join(' ')+'"/>');
$('chart').innerHTML=svg;
$('lines').innerHTML=tags.map((s,i)=>'<b style="color:'+colors[i]+'">━ '+s+'</b>').join('　');
$('note').textContent=shadow?'跳过准入条件，独立检验结构。无效编辑回退父本。':'动态从替换目标的 25% 开始。原有 B0 承接其余权重。两条曲线重叠时可查看表格。';
$('tbl').innerHTML=table(['方案','累计 bp','比 B0','最大回撤 bp','替换期','负增量 bp'],curves.map((a,i)=>{
let peak=0,dd=0;for(let v of a){peak=Math.max(peak,v);dd=Math.max(dd,peak-v)}
let rows=D.labels.filter(x=>x.arm===keys[i]&&x.plan);
return [tags[i],fmt(a.at(-1)),fmt(a.at(-1)-curves[0].at(-1)),fmt(dd),rows.length||'—',fee===5&&rows.length?fmt(rows.reduce((s,x)=>s+Math.min(0,+x.diff_bp),0)):'—']}));
}
$('group').onchange=$('fee').onchange=draw;draw();
$('ed').innerHTML=table(['来源','编辑数','不同计划','训练通过','入围','部署','胜父本'],['Rule','Old','New','Fix'].map(k=>{let r=D.edits.filter(x=>x.arm===k);return [k,r.length,new Set(r.map(x=>x.plan)).size,r.filter(x=>x.status==='accepted').length,...['short','deployed'].map(j=>r.filter(x=>x[j]==='True').length),r.filter(x=>+x.vs_parent>0).length]}));
$('cases').innerHTML=table(['期次','来源','父本','状态','相对父本 bp','相对 B0 bp','原因'],D.edits.map(x=>[x.period,x.arm,x.seed,x.status,fmt(+x.vs_parent),fmt(+x.vs_base),x.reasons||x.veto]));
</script></html>"""
    (OUT / "index.html").write_text(
        page.replace("__PAYLOAD__", json.dumps(obj, ensure_ascii=True).replace("<", "\\u003c")),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
