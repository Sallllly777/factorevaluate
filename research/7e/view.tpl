<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Factor Evolution · 7E 研究复核台</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#152f39;font:15px/1.55 system-ui;font-variant-numeric:tabular-nums}main,header{max-width:1120px;margin:auto;padding:16px 24px}nav{background:#10393e;color:#e0f9ee}header{display:flex;gap:18px;align-items:center;flex-wrap:wrap}header strong{margin-right:auto;letter-spacing:2px}a{color:inherit}select{background:white;border:1px solid #b4caca;color:inherit;padding:8px;border-radius:6px;font:inherit}h1,h2{margin:16px 0 6px;line-height:1.3}p{margin:8px 0 15px;color:#425d66}.controls{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin:16px 0}article,section{background:white;border:1px solid #d7e2e2;padding:16px;border-radius:12px}article{overflow-wrap:anywhere}article strong{display:block;font-size:24px;margin-top:5px}section{margin:12px 0;overflow:auto}table{width:100%;text-align:right;white-space:nowrap;border-collapse:collapse}th,td{border-bottom:1px solid #eef2f2;padding:8px}td:first-child,th:first-child{text-align:left}tr:first-child td{background:#e2f6ef;font-weight:700}.neg{color:#ac401c}.pos{color:#007358}small{color:#516773}svg{display:block;width:100%;min-width:530px}.note{background:#fdf2dc;padding:14px;border-radius:8px}.trace{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(280px,1fr))}b{color:#125358}
</style>
<nav><header><strong>FACTOR EVOLUTION　/　长仓组合</strong><a id="factor" href="../../index.html">返回因子进化工作台 ↗</a></header></nav>
<main><h1>利润来自新因子，还是现金管理？</h1><p id="dates"></p>
<details><summary style="cursor:pointer;color:#065a50;font-weight:bold">启动新研究 · 本机教学模式</summary>
<section id="local">在仓库根目录运行 <code>python -B research/7e/serve7e.py</code>，打开 http://127.0.0.1:8757/。无需密钥。双击 HTML 可直接复核以下历史结果。</section></details>
<div class="controls"><label>生成方式 <select id="arm"><option value="A">经验生成 A</option><option value="H">混合分流 H</option><option value="D">诊断生成 D</option></select></label><label>区间 <select id="year"></select></label><label>成交 <select id="mode"><option value="stress">压力成本</option><option value="normal">常规成本</option></select></label><label>方案 <select id="kind"><option value="main">登记主方案</option><option value="fast">立即恢复</option><option value="cash">空仓持币</option><option value="fixed" selected>固定 20%</option><option value="full">取消主动上限</option></select></label></div>
<div id="cards" class="cards"></div>
<section><b>五轮平均累计交易损益 · 元</b>　<span style="color:#08785e">━ 所选组</span>　<span style="color:#b95317">━ 等权</span>　<span style="color:#4658b0">━ 强规则 R</span><div id="chart"></div><small>横轴为持有日。曲线已含交易费用，表格另扣模型用量费。期末未卖出持仓按账面估值。</small></section>
<section id="table"></section><p id="detail"></p><div id="extra" class="note"></div>
<h2>回放所选组的研究决策</h2><p>切换成本与仓位只重放交易路径。以下为部署前的同一份审核记录，使用匿名父本编号。</p>
<div class="controls"><label>决策点 <select id="origin"></select></label><label>重复 <select id="rep"></select></label><label>父本 <select id="parent"></select></label></div>
<div id="trace" class="trace"></div>
<p>每个父本有四项公共操作和两个生成席。先选出一名，再用留出的审核期决定是否采用。五轮共享同一市场路径，重复数不等于独立年份数。</p>
</main>
<script>
const data=__DATA__, el=k=>document.getElementById(k), val=k=>el(k).value,
fmt=x=>x.toLocaleString('zh-CN',{maximumFractionDigits:2,minimumFractionDigits:2}),
avg=a=>a.reduce((s,x)=>s+x,0)/a.length,
names={A:'经验生成 A',H:'混合分流 H',D:'诊断生成 D',R:'强规则 R',F:'冻结规则 F',E:'动态等权 E',B:'原父本 B',U:'随机 U'}
function options(k,items){el(k).innerHTML=items.map(([v,t])=>'<option value="'+v+'">'+t+'</option>').join('');el(k).value=String(items[0][0])}
function nums(k,n){options(k,Array.from({length:n},(_,i)=>[i,i+1]))}
function render(){
 const d=data[val('year')],m=val('mode'),k=val('kind'),t=d.table[k+m],arm=val("arm"),h=t[arm],net=avg(h.net),ex=d.ex[m]
 el('dates').textContent=d.days[0]+' 至 '+d.days[1]+' · '+d.days[2]+' 个信号日 · 各期本金 100 万元 · 历史模拟 · '+(val('year')>=2025?'沪深300开发段':val('year')<=2014?'新增历史异池，固定 300 只':'历史异池开发段')
 el('cards').innerHTML=[[names[arm]+' · 平均净损益',net],['相对动态等权',net-avg(t.E.net)],['相对强规则 R',net-avg(t.R.net)],['五轮盈利次数',h.net.filter(x=>x>0).length+' / 5']].map(([s,v])=>'<article>'+s+'<strong class="'+(v<0?'neg':'pos')+'">'+(typeof v==='string'?v:fmt(v))+'</strong></article>').join('')
 let lines=[arm,'E','R'].map(a=>{let v=[0];for(let x of t[a].path)v.push(v.at(-1)+x);return v}),lo=Math.min(...lines.flat()),hi=Math.max(...lines.flat()),Y=x=>16+178*(hi-x)/(hi-lo||1)
 el('chart').innerHTML='<svg viewBox="0 0 900 222" role="img" aria-label="三组累计损益"><path stroke="#bcc" d="M95 '+Y(0)+'H890"/><g font-size="13" fill="#49656a"><text x="2" y="18">'+Math.round(hi)+'</text><text x="2" y="195">'+Math.round(lo)+'</text><text x="92" y="219">0</text><text x="862" y="219">'+d.days[2]+'</text></g>'+lines.map((v,i)=>'<polyline fill="none" stroke="'+['#08785e','#b95317','#4658b0'][i]+'" stroke-width="2.2" points="'+v.map((x,j)=>(95+j*794/(v.length-1))+','+Y(x)).join(' ')+'"/>').reverse().join('')+'</svg>'
 el('table').innerHTML='<table><thead><tr>'+['组别','净损益 / 元','所选减该组','所选胜次','成交费用','回撤 bp','期末余仓','基金成交'].map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+[arm,...Object.keys(names).filter(a=>a!==arm&&t[a])].map(a=>{let b=t[a];return '<tr>'+[names[a],fmt(avg(b.net)),a===arm?'—':fmt(net-avg(b.net)),a===arm?'—':h.net.filter((x,i)=>x>b.net[i]).length+'/5',fmt(avg(b.fees)),fmt(avg(b.dd)),fmt(avg(b.residual)),avg(b.fills)].map(x=>'<td>'+x+'</td>').join('')+'</tr>'}).join('')+'</tbody></table>'
 el('detail').textContent=names[arm]+' 五次净损益（元）　'+h.net.map(fmt).join('  /  ')+(k==='main'&&arm==='H'?'。相对等权的同步分块 95% 区间 ['+t.E.ci.map(fmt).join(', ')+']。':'。')
 el('extra').textContent='补充对照 · 混合组 H 的登记主方案，采用当前成本。撤销直接入选的模型结构后均值 '+fmt(ex.undo)+' 元，均衡分流 '+fmt(ex.J)+' 元，'+(val('year')>=2021?'全程目标 98% 短融 ETF':'全程持币')+' '+fmt(ex.passive)+' 元。'
 trace()
}
function gene(g){const f=['父本','反转','低波','流动性','低β','趋势','父本变化','风格残差'];if(typeof g==='number')return ['去风格','平滑','取反','混合反转'][g];return (g[4]?'取负 · ':'')+['相加','相减','乘积','残差','缩放'][g[1]]+'('+f[g[0]]+'，'+f[g[2]]+') · '+[1,5,15][g[3]]+' 日'}
function trace(){
 const r=data[val('year')].trace[val('arm')][+val('origin')][+val('rep')][+val('parent')],t=r.task,fc=r.fc
 el('trace').innerHTML=[['01　诊断与分流','下跌日超额 '+t.d[0]+' bp，重叠 '+fmt(100*t.d[3])+'%。'+(r.source==='D'?'使用缺陷诊断生成':'使用历史经验生成')],['02　已结算经验',t.h.map((x,i)=>gene(i)+' '+x[0]+' bp，亏损概率 '+fmt(100*x[1])+'%').join('<br>')],['03　模型原提案',r.raw.map(gene).join('<br>')||'结构无效，使用回退'],['04　去重与竞争',r.pair.map(gene).join('<br>')+'<br>直接保留 '+r.direct+' 席，六选一冠军为 '+gene(r.op)],['05　复核与反馈','审核增量 '+fmt(r.review[0])+' bp。'+(r.abstain?'概率门弃权，沿用基础审核。':'估计错误概率 '+fmt(100*r.p)+'%。')+(r.take?'采用冠军':'保留父本')+'，因子权重 '+fmt(100*r.w)+'%'],['06　主动资金上限','压力审核期每五日平均超额 '+fmt(fc.edge)+' 元，标准误 '+fmt(fc.se)+' 元。当前方案上限 '+fmt(100*(val('kind')==='fixed'?.2:val('kind')==='full'?1:fc.cap))+'%，实际仓位还受市场风控限制。']].map(([s,q])=>'<article><b>'+s+'</b><p>'+q+'</p></article>').join('')
}
function reset(){nums('origin',data[val('year')].trace.A.length);render()}
options('year',[2026,2025,2013,2014,2015,2016,2021].map(y=>[y,y]));nums('rep',5);nums('parent',36)
el('year').onchange=reset;el('arm').onchange=el('kind').onchange=el('mode').onchange=render
for(const k of ['rep','parent','origin'])el(k).onchange=trace
reset()
if(typeof location!=='undefined'&&location.origin==='http://127.0.0.1:8757'){
 el('factor').href='/factor.html'
 el('local').innerHTML='<p>本机计算，使用固定的历史结构作为候选，无在线推理。留空文件则用合成面板。每组五轮，主动上限固定 20%，现金零息。新结果不并入实验账本。</p><label>随机种子 <input id="seed" type="number" min="0" max="999999" value="705"></label> <label>可选示例面板 <input type="file" id="file" accept=".json"></label><button id="go">开始研究</button><p id="progress"></p><div id="result"></div>'
 el('go').onclick=async()=>{
  el('go').disabled=true;el('progress').textContent='正在诊断、生成候选、审核和执行压力测试，请稍候。';el('result').innerHTML=''
  try{
   const file=el('file').files[0]
   if(file&&file.size>64000000)throw Error()
   const res=await fetch('/demo',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({seed:+val('seed'),panel:file?JSON.parse(await file.text()):null})})
   if(!res.ok)throw Error()
   const out=await res.json()
   el('progress').textContent=(out.source==='synthetic'?'合成面板':'导入面板')+' · D 分流 '+out.d+'/36 · 调用费用 0 元 · 记录保存在 .local/7e/demos/'+out.run+'.json'
   el('result').innerHTML='<table><tr><th>组别</th><th>常规均值</th><th>压力均值</th><th>压力费用</th></tr>'+Object.entries(out.paths).map(([k,v])=>'<tr><td>'+names[k]+'</td>'+['normal','stress','fees'].map(f=>'<td>'+fmt(avg(v.map(z=>z[f])))+'</td>').join('')+'</tr>').join('')+'</table><p>执行上限 20%，第一轮自适应建议 '+out.forecast.cap*100+'%。下面可逐一复核本次的 36 个父本。</p><select id="newparent"></select><p id="newtrace"></p>'
   nums('newparent',36);el('newparent').onchange=()=>{let row=out.rows[+val('newparent')];el('newtrace').textContent=row.source+' · '+row.pair.map(gene).join(' / ')+' → 冠军 '+gene(row.op)+' · 审核增量 '+row.review[0]+' bp · '+(row.take?'采用':'保留父本')}
   el('newparent').onchange()
  }catch{el('progress').textContent='任务未完成，请检查种子、面板格式和本机服务。'}
  finally{el('go').disabled=false}
 }
}
</script></html>
