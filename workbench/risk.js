// One counterfactual path at a time. Period and year cuts use signal date.
const total=(xs,fn=x=>x)=>xs.reduce((n,x,i)=>n+fn(x,i),0);
const avg=(xs,fn)=>xs.length?total(xs,fn)/xs.length:0;
const riskKeys=["转至程序单席","增加第二席","更换提案来源","改变筛选方法"];
function statistics(days){
 let level=0,high=0,dd=0,top=-1,peak=-1,trough=-1,longest=0;
 const net=total(days,d=>d.net),mu=net/days.length;
 const sd=Math.sqrt(total(days,d=>(d.net-mu)**2)/Math.max(1,days.length-1));
 const underwater=days.map((d,i)=>{
   level+=d.net;
   if(level>=high){high=level;top=i}
   if(high-level>dd){dd=high-level;trough=i;peak=top}
   longest=Math.max(longest,i-top);
   return level-high
 });
 const firstRecovery=trough<0?-1:underwater.findIndex((v,i)=>i>trough&&v>=0);
 return {net,dd,peak:days[peak]?.valuation||"期初",trough:days[trough]?.valuation||"无",
  recovery:days[firstRecovery]?.valuation||(dd?"期末未恢复":"无回撤"),longest,underwater,
  vol:sd*Math.sqrt(252),sharpe:sd>1e-10?num(mu/sd*Math.sqrt(252)):"—",worst:Math.min(...days.map(d=>d.net)),
  traded:total(days,d=>d.traded),fees:total(days,d=>d.cost),gross:total(days,d=>d.gross),
  delta:total(days,d=>d.delta),positive:days.filter(d=>d.net>0).length}
}
function account({pool,w,m,s,fee,draw}){
 const source=D.tapes[pool],refMode=ref(pool);
 const arms=(mode,policy="fixed",rep="mean")=>D.mapping.filter(a=>a.mode===mode&&a.policy===policy&&a.weight===w&&(rep==="mean"||a.rep===rep)).map(a=>a.arm);
 const j=["joint","llm","explore"].includes(m)?draw:"mean";
 const paths=[arms(refMode),arms("one"),arms("rule"),arms(m,"fixed",j),arms(m,s,j)];
 const sums={},days=source.days.map(([signal,entry,valuation,period,fold],i)=>{
   const parts=paths.map(ks=>Array.from({length:6},(_,col)=>avg(ks,k=>source.paths[k][i][col])));
   const nets=parts.map(p=>p[0]-fee*p[1]),[gross,traded,buy,sell,position,stale]=parts[4],net=nets[4];
   const delta=net-nets[0],effects=nets.slice(1).map((x,j)=>x-nets[j]);
   sums[period]=(sums[period]||0)+delta;
   if(Math.abs(total(effects)-delta)>1e-7)throw Error("分解未闭合");
   return {signal,entry,valuation,period,fold,gross,traded,buy,sell,position,stale,cost:traded*fee,
    net,base:nets[0],delta,effects,grossDelta:gross-parts[0][0],saved:(parts[0][1]-traded)*fee}
 });
 const risk=statistics(days),parts=riskKeys.map((_,i)=>total(days,d=>d.effects[i]));
 const best=Object.keys(sums).sort((a,b)=>sums[b]-sums[a])[0];
 return {days,risk,parts,best,without:risk.delta-sums[best],curve:sums,
  annual:[...new Set(days.map(r=>r.signal.slice(0,4)))].map(y=>[y,statistics(days.filter(d=>d.signal.startsWith(y)))])}
}
function spark(values,color="#087662"){
 const lo=Math.min(0,...values),hi=Math.max(0,...values),y=v=>10+92*(hi-v)/(hi-lo||1);
 const X=i=>600*i/Math.max(1,values.length-1);const points=values.map((v,i)=>X(i)+","+y(v)).join(" ");
 return `<svg viewBox="0 0 600 112" class="chart" role="img" aria-label="逐日轨迹"><path d="M0 ${y(0)}H600" stroke="#acbbb5" stroke-dasharray="4 4"/><polyline stroke="${color}" stroke-width="1.8" fill="none" points="${points}"/></svg>`
}
function download(name,body,type="application/json"){
 const url=URL.createObjectURL(new Blob([body],{type})),a=document.createElement("a");
 a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1500)
}
function ledgerCSV(days){
 const cols=["signal","entry","valuation","period","fold","gross","traded","buy","sell","position","stale","cost","net","base","delta","grossDelta","saved"];
 const lines=days.map(r=>[...cols.map(c=>r[c]),...r.effects].join(","));
 download("daily.csv",[[...cols,"one_vs_ref","second_slot","proposal","selection"].join(","),...lines].join("\n"),"text/csv")
}
function auditPage(){
 const {pool,w,m,s,fee}=state,x=account(state),r=x.risk,bill=D.billing;
 const tr=Object.keys(x.curve),t=tr.includes(state.t)?state.t:tr[0];
 const td=x.days.filter(d=>d.period===t),active=td.filter(d=>d.stale>0);
 const gd=total(x.days,d=>d.grossDelta),saved=total(x.days,d=>d.saved);
 const plot=color=>spark(r.underwater,color);
 return title("6C　/　日账复算","收益从哪里来，代价有多大？")+`
 <section class="panel"><div class="filters">${opt("样本","pool",pools)}${weightSelect()}${opt("费率","fee",{"0":"0 bp","5":"5 bp","10":"10 bp","15":"15 bp"})}${opt("提案","m",modes)}${opt("筛选","s",policies)}${rep()==="-1"?"":opt("生成","draw",{mean:"三次均值","0":"第一次","1":"第二次","2":"第三次"})}</div>
 <div class="metrics">${metric("净收益 · bp",num(r.net))}${metric("对照 · "+modes[ref(pool)]+"固定",num(r.net-r.delta))}${metric("净增量 · bp",value(r.delta))}</div>
 <p class="callout">${pool==="hs300"?"沪深300 全组合":"仅替代仓"} · ${x.days.length} 日　毛收益 ${num(r.gross)} − 成交费 ${num(r.fees)} = ${num(r.net)} bp。单侧固定本金，不含借券、冲击、利息或折末清算。</p></section>
 <div class="split"><section class="panel"><h2>两种口径核对同一笔增量</h2>
 <div class="metrics">${metric("毛差",value(gd))}${metric("成本节省",value(saved))}${metric("净差",value(gd+saved))}</div>
 ${riskKeys.map((k,i)=>`<div class="row line"><span>0${i+1}　${k}</span>${value(x.parts[i])}</div>`).join("")}
 <p class="small">按同池对照 → 程序单席 → 双席 → 所选提案固定筛选 → 所选筛选依次替换。交互影响归后一步，分解取决于顺序。毛差与成本为另一种分法，不重复相加。</p>
 <p>去掉最佳一期 ${x.best}，增量剩 ${value(x.without)} bp。</p></section>
 <section class="panel"><h2>日频回撤与恢复</h2>
 <div class="metrics">${metric("最大回撤 · bp",num(r.dd))}${metric("最长水下 · 日",r.longest)}${metric("年化夏普",r.sharpe)}</div>
 ${plot("#b3593e")}<p>峰值 ${r.peak} → 谷底 ${r.trough} → ${r.recovery}</p>
 <p>最差单日 ${value(r.worst)} bp　年化波动 ${num(r.vol/100)}%　盈利日 ${r.positive} 天</p>
 <p class="small">按估值日计算，年化系数 √252，零无风险利率。回撤从日累计损益高点计算，最长水下计连续未恢复信号日。</p></section></div>
 <section class="panel"><h2>年度损益与风险 · bp</h2>${table(["信号年","日数","毛收益","费用","净收益","相对增量","年内回撤","夏普"],x.annual.map(([y,a])=>`<tr><td>${y}</td><td>${a.underwater.length}</td><td>${num(a.gross)}</td><td>${num(a.fees)}</td><td>${value(a.net)}</td><td>${value(a.delta)}</td><td>${num(a.dd)}</td><td>${a.sharpe}</td></tr>`).join(""))}<p class="small">按信号年分组，年内重设回撤高点。末年不完整。</p></section>
 <div class="split"><section class="panel"><h2>交易费用压力测试</h2>
 ${table(["每边费率","累计费用","净收益 bp"],[0,5,10,15].map(f=>`<tr class="${+fee===f?"highlight":""}"><td><a href="${link({fee:f})}">${f} bp</a></td><td>${num(f*r.traded)}</td><td>${value(r.gross-f*r.traded)}</td></tr>`).join(""))}
 <p>${r.gross>0&&r.traded>0?"按原订单的盈亏平衡单边费率为 "+num(r.gross/r.traded)+" bp。":"无正的可识别平衡费率。"} 日均成交 / 单侧本金 ${num(r.traded/x.days.length*100)}%。</p><p class="small">费率变化只重算金额，未重新优化下单或改变成交约束。</p></section>
 <section class="panel"><h2>5G 整批模型成本 · 独立账本</h2>
 ${table(["生成","请求","有效","命中 / 未命中 / 输出","应计 ¥"],Object.entries(bill.by_arm).map(([k,v])=>`<tr><td>${k}</td><td>${v.calls}</td><td>${v.valid}</td><td>${v.hit} / ${v.miss} / ${v.output}</td><td>${v.tariff_cny}</td></tr>`).join(""))}
 <p>历史用量应计 ¥${bill.tariff_cny}。账户扣减差额 ¥${bill.balance[0].debit_cny}。现金实付与赠金抵扣均待核。</p><p class="small">各组共用回执，不能重复分摊。人民币不直接扣减组合 bp。本次网页运行无 API 请求。</p></section></div>
 <section class="panel"><div class="row"><h2>逐日执行与研究决定</h2><div class="filters">${opt("期号","drill",choices(tr))}<button id="csv">导出全期日账</button></div></div>
 <div id="detail"></div></section>`
}
function dayTable(){
 const x=account(state),td=x.days.filter(d=>d.period===state.drill),t=state.drill;
 const opts=D.decisions.filter(d=>d.t===t&&d.mode===state.m&&d.policy===state.s&&(rep()==="-1"||state.draw==="mean"||state.draw===d.rep));
 return `<p>${opts.map(d=>`<a href="${link({v:"search",t,r:d.rep})}">${d.rep==="-1"?"原策略":"生成 "+(+d.rep+1)} · ${esc(d.selected)} ↗</a>`).join("　")||"沿用原策略"}　当期净差 ${value(total(td,d=>d.delta))} bp</p>`+
 table(["信号","成交","估值","毛 bp","成交比例","费用","净 bp","对照","净差","受限买 / 卖","总敞口","滞后标记"],td.map(d=>`<tr><td>${d.signal}</td><td>${d.entry}</td><td>${d.valuation}</td><td>${num(d.gross)}</td><td>${num(d.traded,3)}</td><td>${num(d.cost)}</td><td>${value(d.net)}</td><td>${num(d.base)}</td><td>${value(d.delta)}</td><td>${num(d.buy,1)} / ${num(d.sell,1)}</td><td>${num(d.position)}</td><td>${state.pool==="hs300"?"—":num(d.stale,1)}</td></tr>`).join(""))+'<p class="small">三次均值含平均受限笔数，非逐笔成交记录。切换至协同搜索查看原样本、5 bp 下的选式。</p>'
}
