"""Portable offline comparison and course ledger."""

import csv
import json
import zipfile
from pathlib import Path

from review_e import audit

root = Path("reports/recovery_v1")
audit(root)


def rows(name):
    with (root / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


labels = {
    "lm_fixed_hedge10": "追加 · 互补 10%",
    "lm_fixed_cash": "基准 · LM 暂停",
    "champ_fixed_cash": "基准 · 统计暂停",
    "lm_adaptive_select": "主方案 · 自适应择时与替代",
    "lm_fixed_momentum": "对照 · 动量 25%",
    "champ_fixed_hedge10": "追加 · 统计互补 10%",
    "lm_fixed_momentum10": "追加 · 固定动量 10%",
    "lm_adaptive_cash": "只改择时",
    "lm_adaptive_idle": "转移预算后留现金",
    "Flash_fixed_cash": "配对 · Flash",
    "Rule_fixed_cash": "配对 · 程序规则",
    "RM_fixed_cash": "历史规则与记忆",
    "lm_always": "LM 持续运行",
    "base": "公共底仓",
}
data = {}
for s in ["old", "dec", "csi500"]:
    lines = {k: [] for k in labels}
    for r in rows(s + "_daily"):
        if r["arm"] in lines:
            lines[r["arm"]].append([float(r["gross_bp"]), float(r["traded"])])
    data[s] = dict(dates=[r["signal"] for r in rows(s + "_signals")], lines=lines)
html = """<!DOCTYPE html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>5E · 暂停与恢复实验</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1100px;background:#f4f6f5;color:#173849;font:15px/1.6 system-ui;padding:4vw 3vw}h1{margin:10px 0;font-size:clamp(24px,4vw,38px)}section{background:white;border:1px solid #d7e2e4;border-radius:14px;margin:18px 0;padding:18px;overflow:auto}select{color:inherit;background:white;border:1px solid #afc7ca;padding:8px;border-radius:6px;max-width:100%;font-size:14px;margin:4px 8px 4px 0}table{width:100%;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:7px 10px;border-bottom:1px solid #e4eded}td:first-child,th:first-child{text-align:left}tr.sel{background:#e0f3ed}tr.ref{background:#e5edfb}p{margin:6px 0}small{color:#496878}b{color:#06705e}svg{width:100%;min-width:550px;display:block}strong{color:#315ba4}#score{font-size:21px;margin:14px 0}a{color:#245692}</style>
<small>FACTOR EVOLUTION　/　05 E　　历史模拟 · 固定单侧本金</small>
<h1>暂停时，哪一种替代仓位值得保留？</h1>
<p>沪深300 的自动择时与自动选因子同时启用后，收益低于两个基准。追加筛选每次都选中了动量，因此可直接与固定动量核对。</p>
<section>
<select id="sample" aria-label="样本"><option value="old">沪深300 · 已见 696 日</option><option value="dec">沪深300 · 新增 17 日</option><option value="csi500">中证500 可得子样本 · 318 日</option></select>
<label>每边费用 <select id="cost"><option>0</option><option selected>5</option><option>10</option></select>bp</label>
<p id="hint"></p>
<b>方案</b> <select id="pick" aria-label="方案"></select><strong>对照</strong> <select id="ref" aria-label="对照"></select>
<div id="score"></div><svg viewBox="0 0 930 275" id="plot"></svg>
<small>横轴按信号日排列，纵轴为累计净收益 bp。改变费率只重算原订单费用。暂停后分五天逐步退出。</small>
</section>
<section><table><thead><tr><th>方案</th><th>累计净收益</th><th>2024</th><th>2025</th><th>2026</th><th>最大回撤</th><th>费用</th></tr></thead><tbody id="list"></tbody></table></section>
<p>在两项“配对”之间切换，查看单独替换第二代选择的影响。LM 历史路径还含后续结构和权重变化。</p>
<small>模拟多空，未计借券、市场冲击、折末清算或资金利息。新增 12 月未触发暂停，开盘用代理限制。中证500 子样本存在可得性偏差，完整成分的替代仓另列于 satellite.csv。追加结果来自看过原样本后的研究。</small>
<script>
const D=__DATA__, labels=__LABELS__, el=id=>document.getElementById(id),fmt=x=>x.toFixed(2);
for(const id of ['pick','ref']) el(id).innerHTML=Object.keys(labels).map(k=>'<option value="'+k+'">'+labels[k]+'</option>').join('');
el('pick').value='lm_fixed_hedge10';el('ref').value='lm_fixed_cash';
function render(){
const sample=el('sample').value,s=D[sample],cost=+el('cost').value,pick=el('pick').value,ref=el('ref').value;
el('hint').textContent={old:'2024 至 2026 年 11 月。36 期，每期 3 席，追加组不得视为事先指定的主组。',dec:'2026 年 12 月 1 至 23 日。延用前期结构，初始持仓清零。',csi500:'2025 年 8 月至 2026 年 11 月。645 只历史成分中取得 185 只完整数据。'}[sample];
let curves={};el('list').innerHTML=Object.entries(s.lines).map(([k,data])=>{
let net=0,peak=0,dd=0,fees=0,yrs={};curves[k]=[0];
data.forEach(([gross,t],i)=>{let v=gross-cost*t,y=s.dates[i].slice(0,4);net+=v;fees+=cost*t;peak=Math.max(peak,net);dd=Math.max(dd,peak-net);yrs[y]=(yrs[y]||0)+v;curves[k].push(net)});
return '<tr class="'+(k===pick?'sel':k===ref?'ref':'')+'"><td>'+labels[k]+'</td>'+[net,yrs[2024],yrs[2025],yrs[2026],dd,fees].map(v=>'<td>'+(v==null?'—':fmt(v))+'</td>').join('')+'</tr>'
}).join('');
const a=curves[pick],b=curves[ref],lo=Math.min(...a,...b),hi=Math.max(...a,...b),y=v=>235-210*(v-lo)/(hi-lo||1);
el('score').innerHTML='<b>'+fmt(a.at(-1))+'</b> 对 <strong>'+fmt(b.at(-1))+'</strong>　差额 '+fmt(a.at(-1)-b.at(-1))+' bp';
let h='';for(let v of new Set([hi,0,lo]))h+='<text x="2" y="'+(y(v)+4)+'">'+Math.round(v)+'</text><path d="M63 '+y(v)+'H914" stroke="#ccdadd"/>';
for(const [vals,col] of [[b,'#315ba4'],[a,'#06705e']])h+='<polyline fill="none" stroke="'+col+'" stroke-width="2" points="'+vals.map((v,i)=>(63+850*i/(vals.length-1))+','+y(v)).join(' ')+'"/>';
el('plot').innerHTML=h+'<text x="63" y="266">'+s.dates[0]+'</text><text x="912" y="266" text-anchor="end">'+s.dates.at(-1)+'</text>';
}
for(let id of ['sample','cost','pick','ref'])el(id).onchange=render; render();
</script></html>""".replace("__DATA__", json.dumps(data, separators=(",", ":"))).replace(
    "__LABELS__", json.dumps(labels, ensure_ascii=False)
)
(root / "index.html").write_text(html, encoding="utf8")
with zipfile.ZipFile(root / "course-review.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.iterdir()):
        if p.suffix in [".csv", ".json", ".html"]:
            z.write(p, p.name)
    z.write(Path(__file__).with_name("review_e.py"), "review_e.py")
    z.write("docs/module5e.md", "README.md")
    if z.testzip() is not None:
        raise ValueError("invalid archive")
