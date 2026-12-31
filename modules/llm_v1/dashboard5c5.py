"""Self-contained comparison. Reads verified daily ledgers only."""

import csv
import hashlib
import json
from pathlib import Path

OUT = Path("reports/llm_v1/study5c5")


def load(group):
    folder = OUT / group
    path = folder / "daily.csv"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == json.loads((folder / "manifest.json").read_bytes())["files"]["daily.csv"]
    )
    rows = {}
    with path.open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            rows.setdefault(row["arm"], []).append(
                [
                    row["signal"],
                    round(float(row["gross_bp"]), 8),
                    round(float(row["traded"]), 10),
                    row["period"],
                ]
            )
    return rows


page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>因子进化 · 5C.5</title><style>
*{box-sizing:border-box}body{font:15px/1.65 system-ui,'Microsoft YaHei',sans-serif;color:#182e3a;background:#f3f5f3;margin:0}main{max-width:1160px;margin:auto;padding:30px 4%}
header,big{font-size:12px;font-weight:700;letter-spacing:.14em;color:#137265}h1{margin:8px 0 12px;font-size:clamp(22px,4vw,34px)}p{color:#536775;margin:8px 0 16px}
section{padding:18px;background:white;border:1px solid #d8e1dd;border-radius:12px;margin:16px 0}label{display:inline-grid;margin:6px 10px 0 0;gap:3px;font-weight:600;font-size:13px}select{max-width:100%;border:1px solid #abc6bf;background:#fff;font:inherit;padding:8px;border-radius:6px;color:#1a3949}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(146px,1fr));gap:14px;margin:20px 0}.k{font:600 25px/1.6 ui-monospace,monospace}small{color:#60757a}svg{display:block;width:100%}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;white-space:nowrap;padding:7px;border-bottom:1px solid #e3e9ea}th:first-child,td:first-child{text-align:left}tr.sel{background:#def1eb}tr:hover{background:#eef6f3}tbody tr{cursor:pointer}h2{font-size:18px;margin:0}a{color:#136556}.pos{color:#137265}.neg{color:#b74b2b}
</style><main>
<header>FACTOR EVOLUTION　 /　 5C.5</header>
<h1>多代因子，能给组合多赚多少？</h1>
<p>沪深300 历史成分 · 多空模拟 · 固定单侧本金 · 收益按基点累加，100 bp 相当于 1%。</p>
<section><label>观察区间<select id="period"><option value="test">2026 年独立检验</option><option value="dev">2024–2025 年开发期</option></select></label>
<label>策略<select id="arm"></select></label><label>参照<select id="ref"></select></label>
<label>每边交易费用<select id="fee"><option value="5">5 bp · 主设定</option><option value="0">0 bp · 毛收益</option><option value="10">10 bp · 压力</option></select></label>
<div id="nums" class="grid"></div><h2>累计模拟收益 · bp</h2><div id="legend"></div><svg viewBox="0 0 940 300" id="chart"></svg><p id="notes"></p></section>
<section><h2>同一成本下的各组结果</h2><p>点击一行切换策略。R 由规则编辑，RM 增加编辑经验，LM 由模型结合经验选择第二代变换。新版经验在本机参与筛选。</p>
<div style="overflow:auto"><table><thead><tr><th>组合</th><th>累计 bp</th><th>相对参照 bp</th><th>最大回撤 bp</th><th>胜 / 负期</th><th>去掉最佳期的差额</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<p>趋势管理改变的是仓位。固定比例和强制末代用于诊断。每期约 18–20 个信号日，期间连续成交，跨折重置。费用情景仅改变同一持仓的扣费。未扣借券、冲击、研究费用及期末强平。新样本截至 2026 年 11 月 30 日。</p>
<a href="test/summary.csv">独立期汇总</a>　<a href="dev/summary.csv">开发期汇总</a>　<a href="test/pairs.csv">独立期配对区间</a>　<a href="../../../docs/module5c5.md">技术记录</a>
</main>
<script>
const data=DATASET,el=id=>document.getElementById(id),fmt=x=>(Math.abs(x)<.005?0:x).toFixed(2),keys=Object.keys(data.test);
const labels={B0:"原始基准",Buffer:"换仓缓冲",BufferTrend:"缓冲加趋势",First:"第一代",Fixed:"末代固定 35%",Terminal:"强制末代",Strict:"旧审核",Robust:"稳健精英",State:"精英加状态",NoState:"精英加经验",Memory:"状态经验单选",Mix:"低相关精英组合"};
function name(k){let [a,b,c]=k.split("_");return labels[a]+(b?" · "+b:"")+(c?" 加趋势":"")}
for(let id of ["arm","ref"]){el(id).innerHTML=keys.map(k=>'<option value="'+k+'">'+name(k)+'</option>').join("")}
el("arm").value="Mix_LM";el("ref").value="Buffer";
function run(){
let s=data[el("period").value],a=el("arm").value,b=el("ref").value,fee=+el("fee").value;
function stat(k){let v=0,h=0,dd=0,d={},c=[0];s[k].forEach(([date,g,t,p],i)=>{let m=g-fee*t,r=s[b][i];v+=m;h=Math.max(h,v);dd=Math.max(dd,h-v);c.push(v);d[p]=(d[p]||0)+m-r[1]+fee*r[2]});let q=Object.values(d);return {v,dd,c,w:q.filter(x=>x>.00001).length,l:q.filter(x=>x<-.00001).length,total:q.length,best:Math.max(...q)}}
let x=stat(a),y=stat(b),delta=x.v-y.v;
el("nums").innerHTML=[["策略累计",fmt(x.v)],["参照累计",fmt(y.v)],["净增量",fmt(delta)],["胜 / 负 / 总期数",x.w+" / "+x.l+" / "+x.total],["去掉最佳期的差额",fmt(delta-x.best)]].map(([l,v])=>'<div><small>'+l+'</small><div class="k">'+v+'</div></div>').join("");
let high=Math.max(...x.c,...y.c,1),low=Math.min(...x.c,...y.c,0),X=i=>70+835*i/(x.c.length-1),Y=v=>255-225*(v-low)/(high-low);
let code="";for(let i=0;i<=4;i++){let v=low+(high-low)*i/4;code+='<path d="M70 '+Y(v)+'h835" stroke="#e1e7e5"/><text font-size="13" fill="#58707a" x="64" text-anchor="end" y="'+(Y(v)+5)+'">'+Math.round(v)+'</text>'}
code+='<path d="M70 '+Y(0)+'h835" stroke="#8c9f9c" stroke-dasharray="4 4"/>';
for(const [line,color] of [[y.c,"#c27632"],[x.c,"#08736a"]])code+='<polyline fill="none" stroke-width="2" stroke="'+color+'" points="'+line.map((v,i)=>X(i)+','+Y(v)).join(" ")+'"/>';
for(let i=0;i<5;i++){let j=Math.round(i*(s[a].length-1)/4);code+='<text x="'+X(j)+'" y="281" text-anchor="middle" font-size="13" fill="#58707a">'+s[a][j][0]+'</text>'}
el("chart").innerHTML=code;el("legend").innerHTML='<span class="pos">━ '+name(a)+'</span>　<span style="color:#c27632">━ '+name(b)+'</span>';
el("notes").textContent="共 "+s[a].length+" 个信号日。最佳一期贡献 "+fmt(x.best)+" bp，剔除时只扣该期差额，不改变后续决策。";
el("rows").innerHTML=keys.map(k=>{let u=stat(k),d=u.v-y.v;return '<tr class="'+(k===a?'sel':'')+'" data-k="'+k+'"><td>'+name(k)+'</td><td>'+fmt(u.v)+'</td><td class="'+(d>0?'pos':'neg')+'">'+fmt(d)+'</td><td>'+fmt(u.dd)+'</td><td>'+u.w+' / '+u.l+'</td><td>'+fmt(d-u.best)+'</td></tr>'}).join("");
document.querySelectorAll("tbody tr").forEach(row=>row.onclick=()=>{el("arm").value=row.dataset.k;run()});
}
document.querySelectorAll("select").forEach(x=>x.onchange=run);run();
</script></html>"""
if __name__ == "__main__":
    data = {s: load(s) for s in ("dev", "test")}
    (OUT / "index.html").write_text(
        page.replace("DATASET", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")),
        encoding="utf8",
    )
