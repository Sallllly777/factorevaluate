"""Standalone review of paired factor diagnostics. All series are local."""

import json
from pathlib import Path


def render(report, filename):
    keys = ["stages", "years", "paired_changes_bp", "days", "first", "last", "limits", "symbols"]
    data = json.dumps({k: report[k] for k in keys}, allow_nan=False).replace("<", r"\u003c")
    Path(filename).write_text(PAGE.replace("__INPUT__", data), encoding="utf8")


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>沪深300 · 五因子成交约束与成本对照</title>
<style>
*{box-sizing:border-box}body{background:#f1f4f6;color:#162b3c;font:15px/1.6 system-ui,"Microsoft Yahei",sans-serif;margin:0}
main{max-width:1110px;margin:auto;padding:24px 16px 44px}
h1,h2,h3,p{margin:0 0 10px}h1{font-size:clamp(24px,4vw,34px)}h2{font-size:20px}
small,footer,.note{color:#4d6474;font-size:13px}section,header{padding:20px 24px;border-radius:12px;background:white;margin-bottom:16px}
header{background:#123448;color:#fff}header p{color:#e2ebf0}header small{letter-spacing:2px;color:#8ee2cb}
label{display:inline-flex;align-items:center;gap:8px;flex-wrap:wrap}select,button{border:1px solid #ccd7df;border-radius:6px;background:white;padding:8px;color:inherit;font:inherit}
input{accent-color:#147967}button{cursor:pointer}.controls{display:flex;justify-content:space-between;gap:14px;flex-wrap:wrap;margin:10px 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:9px;text-align:right;border-bottom:1px solid #e8eef2}td:first-child,th:first-child{text-align:left}
th{font-size:13px;color:#526d7e;background:#f6f8fa}tr.selected{background:#eaf8f5}
.scroll{overflow-x:auto;margin:12px 0}.neg{color:#a44120}.pos{color:#006656}
b,output{font-variant-numeric:tabular-nums}output{min-width:60px;font-weight:bold}
.chart{min-width:520px}svg{display:block;width:100%;height:auto}footer{padding:6px}
@media(max-width:720px){section,header{padding:16px}th,td{padding:7px}main{padding:12px 8px}}
</style>
<main><header><small>因子进化实验室　 /　 模块一验收</small>
<h1>沪深300 · 交易限制改变了多少收益？</h1><p id="sample"></p>
收盘选股，次日开盘调整，下一开盘估值。最高和最低各 20% 等权，分别以 1 单位本金计算。</header>
<section><h2>固定原口径，切换处理方式</h2>
<div class="controls"><label>对照方案<select id="stage"></select></label>
<label>单边费用<input id="cost" type="range" min="0" max="10" step=".1" value="5"><output id="fee"></output><button id="reset">恢复 5 bp</button></label></div>
<p id="desc" class="note"></p>
<div class="scroll"><table><thead><tr><th>因子</th><th>Rank IC</th><th>毛价差</th><th>换仓成本</th><th>旧净价差¹</th><th>新净价差¹</th><th>变化</th><th>保本单边费用</th></tr></thead><tbody id="table"></tbody></table></div>
<p class="note">¹ 均为日均多空价差，单位 bp。保本费用为毛价差除以日均交易额。滑块只改变成本，不改变持仓。Rank IC 使用原始开盘收益标签，交易限制仅影响组合。</p>
<p id="finding"></p></section>
<section><h2>逐步加入限制，观察净价差</h2><div class="controls">
<label>聚焦因子<select id="factor"></select></label><span id="activity"></span></div>
<div class="scroll"><div class="chart" id="chart"></div></div>
<p class="note">每一行与上一行比较。换股假设在新增股份上市日按公告比例到账。最后一行额外对信号做流通市值回归，分组后仍可能留有规模暴露。</p>
<p id="risk"></p></section>
<section><h2>处理前后的差异有多稳定？</h2>
<p>下表固定单边 5 bp，展示统一流程相对旧流程的净价差变化，单位 bp/日。各年按信号日归属。</p>
<div class="scroll"><table><thead><tr><th>因子</th><th>2022</th><th>2023</th><th>2024</th><th>2025</th><th>全期</th><th>近似 95% 区间</th><th>仅更换限价源</th></tr></thead><tbody id="annual"></tbody></table></div>
<p class="note">按日配对差值，采用 5 阶 Bartlett 权重的 Newey–West 标准误。末列固定换股和持仓逻辑，用米筐日线替换本地规则。区间不包含换股假设错误、幸存者偏差或数据修订风险。</p></section>
<footer id="coverage"></footer>
<footer>历史研究演示。开盘价触限按不利方向拒绝，无排队、市场冲击、整手、借券或融券费模拟。按实际调整的名义敞口扣费，期末按开盘估值，无强制清仓费。结果不代表实盘净收益。</footer></main>
<script>
const data=__INPUT__, $=s=>document.getElementById(s), stages=data.stages;
const labels={A:"A · 三日价差反转",B:"B · 低收盘位置",R:"R · A × B",V:"V · 相对成交量",AV:"AV · A × V"};
const names={before:"原始诊断",members:"修正历史名单",carry:"持仓延续与实际换手",rules:"本地限价规则",checked:"米筐核验限价",integrated:"统一流程（含换股）",size_residual:"额外剔除市值线性影响",local_only:"对照 · 本地限价并换股"};
const desc={members:"保留原分组诊断，修正可在当时验证的历史成分日期。",carry:"缺价或停牌保留敞口，按漂移后的持仓换手，退市持仓暂以最后估值冻结。",rules:"开盘触上限禁买入和回补，触下限禁卖出和开空，未知状态双向拦截。",checked:"米筐核验开盘限价，换股暂不确认到账。",integrated:"米筐核验限价，接收方新增股份上市日假设按比例换股。市值用于暴露监测。",size_residual:"在统一流程上，逐日回归剔除截面分数的对数流通市值线性影响，再分组。",local_only:"持仓和换股与统一流程相同，限价仅使用本地规则。"};
const fmt=(x,n=3)=>x.toFixed(n), net=(r,c)=>r.gross_bp-c*r.traded;
const signed=x=>'<td class="'+(x<0?'neg':'pos')+'">'+(x>0?'+':'')+fmt(x)+'</td>';
const keys=Object.keys(labels), chain=Object.keys(names).slice(0,7);
$('stage').innerHTML=Object.keys(names).slice(1).map(s=>'<option value="'+s+'">'+names[s]+'</option>').join('');
$('factor').innerHTML=keys.map(k=>'<option value="'+k+'">'+labels[k]+'</option>').join('');
$('factor').value='AV';$('stage').value='integrated';
$('sample').textContent='2022—2025　·　'+data.symbols+' 只历史成分股　·　'+data.days+' 个信号日　·　'+data.first+' 至 '+data.last;
$('coverage').textContent='米筐 RQAlpha 与 BaoStock 交叉核验。历史成分内有报价的活跃股票日 '+data.limits.members.matched_active.toLocaleString()+' 个，限价未知 '+data.limits.members.unknown+' 个。成分名单仍有 1 个缺失报价的股票日，禁止成交。';
function draw(){
 const c=Number($('cost').value), s=$('stage').value, k=$('factor').value;
 $('fee').textContent=fmt(c,1)+' bp';$('desc').textContent=desc[s];
 $('table').innerHTML=keys.map(i=>{
 const r=stages[s][i],a=net(stages.before[i],c),b=net(r,c);
 return '<tr class="'+(k===i?'selected':'')+'"><td>'+labels[i]+'</td><td>'+fmt(r.rank_ic,5)+'</td><td>'+fmt(r.gross_bp)+'</td><td>'+fmt(r.traded*c)+'</td>'+signed(a)+signed(b)+signed(b-a)+'<td>'+fmt(r.gross_bp/r.traded,2)+'</td></tr>'}).join('');
 $('finding').textContent='当前费用下，'+keys.filter(i=>net(stages[s][i],c)>0).length+' / 5 个因子的日均净价差为正。';
 const full=stages.integrated[k], adjusted=stages.size_residual[k];
 $('activity').textContent='统一流程受限买入或回补 '+full.blocked_buy+' 次，卖出或开空 '+full.blocked_sell+' 次';
 const vals=chain.map(i=>net(stages[i][k],c)), lo=Math.min(...vals),hi=Math.max(...vals);
 const scale=x=>252+432*(x-lo)/Math.max(hi-lo,.000001);
 let svg='<svg viewBox="0 0 880 276" role="img" aria-label="分阶段净价差，横轴为日均基点"><g font-size="15" fill="#294658"><text x="250" y="17">较低</text><text x="655" y="17">较高</text><text x="772" text-anchor="end" y="17">净价差</text><text x="873" text-anchor="end" y="17">相邻变化</text>';
 chain.forEach((id,j)=>{const y=41+j*36,x=scale(vals[j]);
 svg+='<text x="0" y="'+(y+5)+'">'+names[id]+'</text><path stroke="#d9e3e9" d="M252 '+y+'H684"/>';
 if(j)svg+='<path stroke="#248073" stroke-width="2" d="M'+scale(vals[j-1])+' '+(y-36)+' L'+x+' '+y+'"/>';
 svg+='<circle cx="'+x+'" cy="'+y+'" r="5" fill="#10695d"/><text x="772" text-anchor="end" y="'+(y+5)+'">'+fmt(vals[j])+'</text><text x="873" text-anchor="end" y="'+(y+5)+'">'+(j?fmt(vals[j]-vals[j-1]):'—')+'</text>';});
 $('chart').innerHTML=svg+'</g></svg>';
 $('risk').textContent=k+' 的日均绝对市值暴露从 '+fmt(full.mean_abs_size_z)+' 降至 '+fmt(adjusted.mean_abs_size_z)+' 个截面标准差，净价差变化 '+fmt(net(adjusted,c)-net(full,c))+' bp/日。';
 $('annual').innerHTML=data.paired_changes_bp.map(row=>{const i=row.factor;return '<tr class="'+(k===i?'selected':'')+'"><td>'+i+'</td>'+Object.values(data.years[i]).map(y=>signed(y.delta_bp)).join('')+signed(row.net_change_bp)+'<td>['+fmt(row.lower95)+', '+fmt(row.upper95)+']</td>'+signed(row.vendor_vs_local)+'</tr>'}).join('');
}
['cost','stage','factor'].forEach(k=>$(k).addEventListener('input',draw));$('reset').onclick=()=>{$('cost').value=5;draw()};draw();
</script></html>"""
