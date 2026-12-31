function session62(){
 return location.hostname==="127.0.0.1"&&document.querySelector('meta[name="session62"]')?.content
}
function liveControls(){
 if(!session62())return '<small>实时生成请在项目目录运行 <code>python -m workbench.serve62</code>。公开页面不接收密钥。</small>';
 return `<details id="paid62"><summary>实时生成 · 自带 DeepSeek Key</summary>
 <p>仅发通用语法、匿名训练指标、操作编号与已结算经验。每代 1 次，本次最多 ${selection6.depth} 次，按高峰价预留 ¥${num(.006848*selection6.depth,6)}。本机服务最多 3 次。</p>
 <label>仅本任务使用<input type="password" id="key62" autocomplete="off" spellcheck="false" placeholder="DeepSeek API Key"></label>
 <p class="small">设置好参数再输入。密钥仅经本机服务发往 DeepSeek，不写入项目或任务记录。停止后已发请求仍可能计费。</p>
 <button id="live62" class="strong" ${runState?"disabled":""}>确认费用并实时生成</button></details>`
}
function liveAsk62(token){
 const field=$("key62");
 let key=field.value.trim();
 field.value="";
 if(!session62()||!(/^[!-~]{12,512}$/).test(key))throw Error("请在本机页面检查密钥格式。");
 token.clear=()=>{key=""};
 return async packet=>{
  if(runState!==token||!key)throw Error("已停止");
  const response=await fetch("/generate",{method:"POST",cache:"no-store",redirect:"error",
   headers:{"Content-Type":"application/json","X-Session":session62()},body:JSON.stringify({key,packet})});
  if(!response.ok)throw Error(({401:"密钥验证失败",429:"本机三次预算已用完。如需新任务，请重启服务。",403:"请重新打开本机服务页面"})[response.status]||"模型请求失败，已停止，未自动重试。");
  return response.json()
 }
}
function clean62(x){
 if(!x||x.model!=="deepseek-flash"||!x.ideas||!["hit","miss","output","cost","ms"].every(k=>Number.isFinite(x[k])&&x[k]>=0)
   ||x.hit+x.miss>2400||x.output>256||x.cost>.006849)throw Error("提案回执缺失或格式不符");
 const ideas={};
 for(const k of ["a","b"]){
  if(typeof x.ideas[k]==="string"&&/^[a-zA-Z0-9(), ]{1,120}$/.test(x.ideas[k]))ideas[k]=x.ideas[k];
  if(Number.isInteger(x.ideas[k+"Aim"]))ideas[k+"Aim"]=x.ideas[k+"Aim"]
 }
 return {ideas,model:x.model,hit:x.hit,miss:x.miss,output:x.output,cost:x.cost,ms:x.ms,tariff:x.tariff===2?2:1,boundary:!!x.boundary}
}
function label62(a){
 return a.ast?esc(a.formula):op[a.op]+(a.source==="fallback"?" · 规则补位":"")
}
function path62(rounds){
 if(!rounds.length)return "";
 const receipts=rounds.filter(r=>r.receipt).map(r=>r.receipt);
 const trained=events6.filter(e=>e.stage==="修改与训练");
 const scale=Math.max(.01,...trained.map(e=>Math.abs(e.gain)));
 return `<section class="panel"><div class="row"><h2>进化路线 · ${esc(selection6.seed)}</h2>${tag(receipts.length?(result6?.replay||runState?.replay?"Flash 回放":"Flash 实时"):"规则搜索")}</div>
 <div class="route62">${rounds.map(r=>`<article><small>G${r.gen}　${defect[r.issue]} · 经验 ${r.memory.length}</small>
 ${r.slate.map((a,i)=>{
  const e=trained.filter(e=>e.gen===r.gen)[i],next=e&&events6.some(t=>t.advance===e.id&&t.gen===r.gen), best=e&&result6?.best===e.id;
  return `<div class="${next?"lead62":""}"><code>${label62(a)}</code><div class="bar62">${e?`<i style="width:${Math.abs(e.gain)/scale*50}%;${e.gain>=0?"left:50%":"right:50%;background:#bf6b42"}"></i>`:""}</div>
  <div class="row"><small>${best?"送审":next?"本代领先":e?"留档":"计算中"}</small>${e?value(e.gain,2):"…"}</div></div>`}).join("")}</article>`).join("")}</div>
 <small>横条以零为中心，表示相对上代的训练目标分变化。每代沿领先分支继续，全程只送审一个候选。</small>
 ${receipts.length?`<p class="small">${receipts.length} 次原始调用　输入 ${total(receipts,x=>x.hit+x.miss)} / 输出 ${total(receipts,x=>x.output)} tokens　应计 ¥${num(total(receipts,x=>x.cost),6)}　等待 ${num(total(receipts,x=>x.ms)/1000,1)} 秒　规则补位 ${total(rounds,r=>r.fail.length)} 个</p>`:""}</section>`
}
function diagnosis62(issue,v,c){
 return {exposure:"日均最大风格敞口 "+num(v.risk,3)+" > "+(c.goal==="risk"?.38:.65),
 turnover:"日均成交 "+num(100*v.turn,1)+"% > "+(c.goal==="cost"?20:65)+"%",
 weak:"训练净收益 "+signed(v.net)+" bp，低于零",
 decay:"近 20 日日均净收益 "+signed(v.tail)+" bp，低于零",
 drawdown:"最大回撤 "+num(v.dd)+" bp > "+num(Math.max(100,v.net))+" bp",
 healthy:"未触及诊断阈值，继续探索增量"}[issue]
}
function idea62(a){
 return `<p><b>${label62(a)}</b>　目标 · ${defect[issue62[a.aim]]||"未标注"}</p><small>${esc(explain62(a.ast))}。x 指本代输入，每层结果重新做截面排名。${a.formula==="mix(x,reverse(x),30)"?"原信号占 30%，反向信号占 70%，排序方向相当于直接反向。":""}</small>`
}
function bindLive62(){
 if(session62())$("live62").onclick=()=>launch6(null,true);
}

let caseSeed62="CN03",arm62="LM";
function caseView62(){
 const seed=caseSeed62,arm=arm62,book=D.study62.cases[seed],r=book[arm],stats=D.study62.results;
 const old=[events6,result6,selection6];
 let journal,route;
 try{
  selection6=r.config;result6={...r,replay:true};
  events6=[{stage:"诊断",train:r.nodes[0].train,issue:r.rounds[0].issue}];
  for(const g of r.rounds){
   events6.push({...g,stage:"检索",parent:g.gen===1?seed:r.rounds[g.gen-2].advance});
   const parent=g.gen===1?r.nodes[0]:r.nodes.find(n=>n.id===r.rounds[g.gen-2].advance);
   for(const n of r.nodes.slice(g.gen*2-1,g.gen*2+1)){
    events6.push({...n,stage:"修改与训练",gen:g.gen,gain:n.train.score-parent.train.score})
   }
   events6.push({stage:"代际反馈",gen:g.gen,advance:g.advance})
  }
  journal=journal6();route=path62(r.rounds);
 }finally{[events6,result6,selection6]=old}
 const keys=["R","RM","L","LM"],base=r.baseline.summary.net;
 let gap=0;
 return `<div class="row title"><div><div class="eyebrow">6D.2　/　沪深300　·　2025 年逐股回放</div><h1>同一父本，四条研究路径</h1></div>
 <button id="back62">← 实验结果</button></div>
 <div class="lab"><aside><section class="panel"><h2>选择实验</h2>
 <div class="form6"><label>父本<select id="seed62">${Object.keys(D.study62.cases).map(k=>`<option ${k===seed?"selected":""}>${esc(k)}</option>`).join("")}</select></label>
 <code>${esc(D.formulas[seed])}</code>
 <div class="pair6"><button data-case="CN03">CN03 改善</button><button data-case="CN10">CN10 失利</button></div></div>
 <p>切换研究方法，比较同一父本的留出期增量。</p>
 ${keys.map(k=>`<button class="row method62 ${arm===k?"strong":""}" data-arm62="${k}">${arms[k]}<b>${signed(book[k].delta)} bp</b></button>`).join("")}
 <small>每组 3 代 × 2 个候选，5 日调仓，每边 5 bp。真实回执与计算结果回放，不再调用 API。</small></section>
 <section class="panel"><h3>36 个父本等权 · 净 bp</h3>
 ${table(["方法","净收益","回撤"],keys.map(k=>`<tr><td>${arms[k]}</td><td>${num(stats[k].net)}</td><td>${num(stats[k].dd)}</td></tr>`).join(""))}
 <small>每个子账户独立计费，拒绝时保留父本。共用 82 个留出日。</small></section></aside>
 <div class="labbody">${route}
 <section class="panel"><div class="row"><h2>${seed}　·　${arms[arm]}</h2>${tag(r.accepted?"采用挑战者":"保留父本")}</div>
 <div class="metrics">${metric("原始净收益 · bp",value(base))}${metric("最终净收益 · bp",value(base+r.delta))}${metric("较规则 + 记忆 · bp",value(r.delta-book.RM.delta))}</div>
 <div class="callout"><code>${esc(r.best)}</code><br>审核净收益 ${value(r.control.net)} → ${value(r.challenger.net)} bp。${r.reasons.join(" · ")||"通过审核。"}　留出期若采用，增量 ${value(r.test.summary.net-base)} bp。</div>
 <p>挑战者相对父本 · 累计净差 ${r.accepted?"":"（未采用）"}</p>
 ${spark(r.test.days.map((d,i)=>gap+=d.net-r.baseline.days[i].net))}
 <div class="row small"><span>${r.test.summary.start} 信号</span><span>${r.test.summary.end} 估值</span></div></section>
 ${journal}</div></div>`
}
function bindCases62(){
 $("seed62").onchange=e=>{location.hash=caseURL(e.target.value,arm62)};
 $("back62").onclick=()=>{location.hash="v=overview"};
 $("view").onchange=null;
 $("view").onclick=e=>{
   const k=e.target.closest("button")?.dataset;
   if(k?.case||k?.arm62)location.hash=caseURL(k.case||caseSeed62,k.arm62||arm62)
 }
}
