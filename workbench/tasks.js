// This module is loaded before the main router. Do not access D at module scope.
let privateData=null,selection6={seed:"CN02",hold:5,depth:3,fee:5,goal:"net",memory:true};
let runState=null,events6=[],result6=null,log6=[],archiveLoaded=false,unit6="basket",fast6=false;
const goalNames={net:"净收益优先",risk:"降低回撤",cost:"降低成交"};
const getPanel=()=>unit6==="basket"?D.baskets:privateData;
const unitName=u=>u==="stock"?"本机逐股":"20 个研究篮子";
const key6=()=>"factor-studio-"+D.meta.code;
const saved6=()=>{try{localStorage.setItem(key6(),JSON.stringify(log6.slice(0,12)))}catch{}};
function pickup(){
 if(archiveLoaded)return;
 archiveLoaded=true;
 try{
  const list=JSON.parse(localStorage.getItem(key6())||"[]");
  for(const r of list.slice(0,12)){
   validTask(r.config);
   if(r.code===D.meta.code&&["basket","stock"].includes(r.unit)&&Number.isFinite(r.delta)&&typeof r.best==="string"&&typeof r.choice==="string")
    log6.push(r)
  }
 }catch{}
}
function menu6(name,key,values){
 return `<label>${name}<select data-task="${key}" id="set-${key}" ${runState?"disabled":""}>${Object.entries(values).map(([id,n])=>`<option value="${esc(id)}" ${String(selection6[key])===id?"selected":""}>${esc(n)}</option>`).join("")}</select></label>`
}
function taskView(){

 pickup();
 const b=D.baskets,p=getPanel(),opt6=Object.fromEntries(b.factors.map(k=>[k,k+"　"+(D.names[k]||factorNames[k]||"")]));
 const current=selection6.seed;
 return `<div class="row title"><div><div class="eyebrow">6D.2　/　研究实验室　·　2025</div><h1>启动一次因子研究</h1></div><div class="tabs">${tag(unitName(unit6))}<button id="case62" ${runState?"disabled":""}>逐股四组对照 →</button><a class="btn" href="#tour=1">历史案例演示 →</a></div></div>
 <div class="lab"><aside><section class="panel"><div class="row"><h2>实验设置</h2><small>本地计算</small></div>
 <div class="form6">${menu6("初始因子","seed",opt6)}<code>${esc(D.formulas[current])}</code>
 ${menu6("研究目标","goal",goalNames)}
 <div class="pair6">${menu6("进化上限","depth",{1:"1 代",2:"2 代",3:"3 代"})}${menu6("调仓间隔","hold",{1:"每日",5:"5 日",10:"10 日"})}</div>
 <div class="pair6">${menu6("每边费用","fee",{0:"0 bp",5:"5 bp",10:"10 bp",15:"15 bp"})}${menu6("历史经验","memory",{true:"启用",false:"关闭"})}</div>
 <label class="tick"><input type="checkbox" id="rapid" ${fast6?"checked":""}>快速运行，略去讲解停顿</label>
 <button class="strong" id="launch" ${runState?"disabled":""}>${runState?"正在研究…":"▶　运行规则智能体"}</button>
 ${liveControls()}
 ${runState?'<button id="cancel">停止任务</button>':''}
 </div>
 <p class="small">规则模式和回放均不调用 API。只有本机实时生成会向模型发送摘要。</p>
 </section>
 <section class="panel"><h3>数据与复验</h3><p>${unit6==="basket"?"沪深300 成分聚合，每篮至少 "+b.minimum+" 只。模拟篮子的换仓，未逐股执行。":"沪深300 历史成分并集 "+p.width+" 只。使用交易许可、ST 与换股记录。仅在当前页面处理。"}</p>
 <details><summary>切换数据或导入任务</summary>
 <p class="small">仅接受本机生成且摘要一致的 private-stock.json。请勿上传到 GitHub。</p>
 <label class="file">载入逐股文件<input type="file" id="stocks" accept=".json" ${runState?"disabled":""}></label>
 ${privateData?'<button id="switchPanel">切换至'+unitName(unit6==="stock"?"basket":"stock")+'</button>':""}
 <label class="file">复算导出的研究记录<input type="file" id="loadJob" accept=".json" ${runState?"disabled":""}></label>
 </details></section></aside>
 <div class="labbody"><div role="status" id="taskstatus"></div><div id="progress6"></div><div id="report6"></div><div id="log6"></div></div></div>`
}
function progress6(){
 const p=getPanel(),end=events6.at(-1),stage=end?.stage||"就绪";
 const steps=["诊断","检索","修改与训练","代际反馈","审核锁定","留出验证"];
 const row=steps.indexOf(stage==="实时提案"?"检索":stage);
 return `<section class="panel"><div class="row"><h2>${esc(selection6.seed)}　研究进度</h2>${tag(result6?"已完成":runState?stage:"等待启动")}</div>
 <div class="rail">${steps.map((s,i)=>`<div class="${i===row?"now":i<row?"passed":""}"><b>${i<row?"✓":"0"+(i+1)}</b>${s}</div>`).join("")}</div>
 ${events6.length?`<div class="callout"><b>${stage}　</b>${stepText(end)}</div>`:`<p class="callout">选择父本后点击「运行规则智能体」。系统将实际计算最多 ${selection6.depth*2} 个新结构。末段收益只在决定锁定后揭示。</p>`}
 <div class="parts6">${Object.values(windows6).map(([a,b],i)=>`<div><small>${["训练 · 修改","审核 · 锁定","留出 · 检验"][i]}</small><h3>${b-a} 个信号日</h3><small>${p.dates[a]} 至 ${p.dates[b-1]}</small></div>`).join("")}</div>
 <p class="small">各段独立空仓起步，间隔 2 个信号日。T+1 开盘成交，T+2 估值。所有新任务和历史 5G 的组合收益分别记账。</p></section>`
}
function stepText(e){
 if(e.stage==="实时提案")return "第 "+e.gen+" 代 · "+defect[e.issue]+"。已检索 "+e.memory.length+" 条经验，"+(runState?.replay?"读取历史提案。":"等待 DeepSeek 生成两个结构…");
 if(e.stage==="诊断")return defect[e.issue]+"，父本训练净收益 "+value(e.train.net)+" bp，最大回撤 "+num(e.train.dd)+" bp。";
 if(e.stage==="检索")return "第 "+e.gen+" 代 · "+defect[e.issue]+"。检索 "+e.memory.length+" 条 2024 年证据，计划测试 "+e.slate.map(label62).join("、")+"。";
 if(e.stage==="修改与训练")return esc(e.id)+" 的训练净收益 "+value(e.train.net)+" bp，目标分变化 "+value(e.gain,3)+"。";
 if(e.stage==="代际反馈")return esc(e.advance)+" 在本代二选一中领先，保留此前所有候选。";
 if(e.stage==="审核锁定")return "锁定 "+esc(e.choice)+"。"+e.reasons.join("，");
 return "最终采用 "+esc(e.result.choice)+"，相对父本净增量 "+value(e.result.delta)+" bp。";
}
function journal6(){
 if(!events6.length)return `<section class="panel"><h2>每一步都可以追问</h2>
 <div class="case"><b>01　为什么改这个因子？</b><p>用训练净收益、换手、风格暴露和回撤诊断缺陷。检索历史同父本与同缺陷的研究结果。</p></div>
 <div class="case"><b>02　如何产生下一代？</b><p>比较两种实际变换后的截面排名，沿本代得分较高的路径继续。每一代都保留参加最终选拔的资格。</p></div>
 <div class="case"><b>03　更好的训练结果能否延续？</b><p>只允许一名挑战者进入审核。拒绝后还会报告它在留出期的表现，展示错过的收益或避免的损失。</p></div></section>`;
 const diag=events6[0],rounds=events6.filter(e=>e.stage==="检索");
 return `<section class="panel"><div class="row"><h2>研究路径与训练反馈</h2>${tag(defect[diag.issue],"warm")}</div>
 <p>${stepText(diag)}日均成交比例 ${num(diag.train.turn*100)}%，平均最大风格敞口 ${num(diag.train.risk,3)}。</p>
 ${rounds.map(r=>{
  const children=events6.filter(x=>x.gen===r.gen&&x.stage==="修改与训练");
  const input=r.gen===1?diag.train:events6.find(x=>x.stage==="修改与训练"&&x.id===r.parent)?.train;
  const next=events6.find(x=>x.gen===r.gen&&x.stage==="代际反馈")?.advance;
  return `<div class="round6"><div class="row"><b>G${r.gen}　${defect[r.issue]}</b><small>${r.memory.length} 条历史经验</small></div>
  <p class="small">${input?diagnosis62(r.issue,input,selection6):""}</p>
  <div class="branch6">${r.slate.map((a,j)=>{const e=children[j];return `<div class="${e&&next===e.id?"winner":""}"><div class="row"><b>${label62(a)}</b>${e&&next===e.id?tag("本代领先"):""}</div>
  <code>${e?esc(e.id):"正在计算"}</code>
  ${e?`<p>训练 ${value(e.train.net)} bp　回撤 ${num(e.train.dd)}</p><small>分数变化 ${value(e.gain,3)}　日均成交 ${num(e.train.turn*100,1)}%　风格 ${num(e.train.risk,3)}<br>改后诊断 · ${defect[diagnose6(e.train,selection6)]}</small>`:""}</div>`}).join("")}</div>
  ${r.fail?.length?`<p>校验未通过，规则补位　${esc(r.fail.join("、"))}</p>`:""}
  <details><summary>查看结构含义、选择依据与经验来源</summary>${r.slate.map(a=>a.ast?idea62(a):`<p><b>${op[a.op]}</b>　优先分 ${num(a.score,3)} · 历史贡献 ${value(.8*a.prior,3)} · 先前试验贡献 ${value(.6*a.feedbackScore,3)}</p><small>${a.op==="liquid"?"按成交额标准化排名缩放信号。":desc[a.op]}</small>`).join("")}
  ${r.memory.length?table(["来源","结构 ↗","原缺陷","修复 bp/日"],r.memory.map(h=>`<tr><td>${h.p}</td><td><a href="${link({v:"line",p:h.p,a:"LM",g:h.g})}"><code>${esc(h.child)}</code></a></td><td>${defect[h.issue]}</td><td>${value(h.repair,3)}</td></tr>`).join("")):"<p>本代未使用历史证据。</p>"}</details></div>`
 }).join("")}
 <details><summary>评分与模拟假设</summary><p>日均净收益 − 风险惩罚系数 × 回撤 / 日数 − 成本偏好 × 日均成交 − 2 × 风格敞口。风险优先系数 0.55，其他 0.18。成本优先另罚 4 倍成交。按中心化截面排名分配多空权重，单边上限为 1，持有间隔内随价格漂移。无借券及冲击模型，段末不清仓。</p></details>
 </section>`
}
function outcome6(r){
 const a=r.baseline.summary,b=r.test.summary;
 let x=0;
 return `<section class="panel"><div class="row"><h2>留出期结果 · ${unitName(r.unit)}</h2><button id="saveJob">↓ 导出任务</button></div>
 <div class="metrics">${metric("父本净收益 · bp",value(a.net))}${metric("挑战者净收益 · bp",value(b.net))}${metric("最终采用增量 · bp",value(r.delta))}</div>
 <div class="callout"><b>${r.accepted?"采用新结构":"保留父本"}</b>　<code>${esc(r.choice)}</code><br>${r.reasons.join(" · ")||"挑战者通过审核。"} ${!r.accepted?"若强制替换，留出期相对损益为 "+value(b.net-a.net)+" bp。":r.delta>0?"留出期优于父本。":"审核通过后，留出期仍落后父本。"}</div>
 <p><b>挑战者对父本的累计净差</b>　<code>${esc(r.best)}</code></p>
 ${spark(r.test.days.map((d,i)=>x+=d.net-r.baseline.days[i].net))}
 <div class="row small"><span>${b.start} 信号</span><span>${b.end} 估值</span></div>
 ${table(["区间","净 bp","回撤","费用","风格","受限笔数"],[["审核 · 父本",r.control],["审核 · 挑战",r.challenger],["留出 · 父本",a],["留出 · 挑战",b]].map(([k,v])=>`<tr><td>${k}</td><td>${value(v.net)}</td><td>${num(v.dd)}</td><td>${num(v.fees)}</td><td>${num(v.risk,3)}</td><td>${r.unit==="stock"?v.blocked:"—"}</td></tr>`).join(""))}
 <p class="small">训练目标须提高，审核净收益须胜出，回撤不超过父本的 1.2 倍，最大风格敞口的日均增量不超过 0.15，训练与审核不得出现空信号调仓。重复查看留出期会产生选择偏差。</p>
 ${r.agent==="flash"?"<small>如需配对，请切换历史经验设置并单独启动。导入任务只用保存的回执复算。</small>":`<button id="opposite">同条件${r.config.memory?"关闭":"开启"}记忆再跑</button>`}</section>`
}
function recent6(){
 if(!log6.length)return "";
 const r=log6[0],other=log6.find(x=>x.agent===r.agent&&x.unit===r.unit&&["seed","goal","hold","fee","depth"].every(k=>x.config[k]===r.config[k])&&x.config.memory!==r.config.memory);
 return `<section class="panel"><h2>最近任务 · 同版本最多保留 12 条</h2>
 ${other?`<p class="callout">同条件下，开启记忆相对关闭记忆的采用增量为 ${value((r.delta-other.delta)*(r.config.memory?1:-1))} bp。两次共用同一留出期。</p>`:""}
 ${table(["范围","设置","采用结构","相对父本","复验"],log6.map((x,i)=>`<tr><td>${unitName(x.unit)} · ${x.agent==="flash"?"Flash":"规则"}</td><td>${esc(x.config.seed)} · ${x.config.depth}代 / ${x.config.hold}日 / ${x.config.fee}bp · ${goalNames[x.config.goal]} · ${x.config.memory?"有":"无"}记忆</td><td><code>${esc(x.choice)}</code></td><td>${value(x.delta)}</td><td><button data-repeat="${i}" ${runState?"disabled":""}>离线复跑</button></td></tr>`).join(""))}
 <small>只在浏览器本地保留摘要。跨设备请导出任务。改变研究范围后请重新载入相应数据。</small></section>`
}
function paint6(){
 if(state.v!=="task")return;
 $("progress6").innerHTML=progress6();
 $("report6").innerHTML=path62(events6.filter(e=>e.stage==="检索"))+(result6?outcome6(result6):"")+journal6();
 $("log6").innerHTML=recent6();
 if(result6){
  $("saveJob").onclick=()=>download("research-6d.json",JSON.stringify(result6,null,2));
  if(result6.agent!=="flash")$("opposite").onclick=()=>{selection6.memory=!selection6.memory;launch6()}
 }
}
function error6(err){if(state.v==="task")$("taskstatus").textContent=String(err.message||err)}
function rerun6(r){
 try{
  validTask(r.config);
  if(!/^[0-9a-f]{64}$/.test(r.code)||r.data!==(r.unit==="stock"?D.meta.privatePanel:D.meta.baskets)||!["stock","basket"].includes(r.unit)||!Number.isFinite(r.delta)||typeof r.choice!=="string")throw Error("数据或记录格式不符");
  if(r.code!==D.meta.code&&!confirm("记录来自另一工作台版本。是否在相同样本上用当前引擎重算并比较？历史数值仅供参考。"))return;
  if(r.unit==="stock"&&!privateData)throw Error("先加载本机逐股文件");
  unit6=r.unit;selection6={...r.config};launch6(r)
 }catch(e){error6(e)}
}
async function launch6(previous,paid=false){
 if(runState)return;
 const token={replay:previous?.agent==="flash"};
 const config={...selection6},panel=getPanel();
 let ask;
 try{
  if(paid)ask=liveAsk62(token);
  if(token.replay)ask=p=>clean62(previous.rounds[p.g-1].receipt);
 }catch(e){error6(e);return}
 runState=token;events6=[];result6=null;render();
 try{
  for await(const e of drive62(panel,config,ask)){
   if(runState!==token)return;
   events6.push(e);
   if(e.result)result6={...e.result,replay:token.replay};
   paint6();
   if(!e.result)await new Promise(resolve=>setTimeout(resolve,fast6?5:450));
  }
  const {unit,code,data,choice,best,delta}=result6;
  const rounds=result6.rounds.map(r=>({receipt:r.receipt}));
  log6.unshift({unit,code,data,config,choice,best,delta,agent:result6.agent,rounds});log6=log6.slice(0,12);saved6();
  runState=null;render();
  if(previous){
   const aligned=previous.choice===choice&&Math.abs(previous.delta-delta)<1e-6;
   error6(previous.code!==code?"跨版本比较，历史记录 "+String(previous.version)+" → "+result6.version+"。采用结构"+(previous.choice===choice?"相同":"改变")+"，净增量变化 "+signed(delta-previous.delta)+" bp。":aligned?"复算一致，采用结构和净增量均匹配。":"原记录的采用结构或损益与重算不符。")
  }
 }catch(e){if(runState===token){runState=null;render();error6(e)}}finally{token.clear?.()}
}
function bind6(){

 $("view").onclick=null;
 $("case62").onclick=()=>{if(!runState)location.hash=caseURL(selection6.seed,selection6.memory?"LM":"L")};
 bindLive62();
 paint6();
 $("launch").onclick=()=>launch6();
 $("rapid").onchange=e=>{fast6=e.target.checked};
 if(runState)$("cancel").onclick=()=>{runState.clear?.();runState=null;events6=[];result6=null;render()};
 $("view").onchange=async e=>{
  const k=e.target.dataset.task;
  if(runState)return;
  try{
   if(k){
    const v=e.target.value;
    selection6[k]=k==="memory"?v==="true":typeof selection6[k]==="number"?+v:v;
   }else if(e.target.id==="stocks"||e.target.id==="loadJob"){
    const file=e.target.files[0];if(!file)return;
    if(file.size>(e.target.id==="stocks"?26000000:2000000))throw Error("文件大小超过限制");
    const buf=await file.arrayBuffer();
    if(e.target.id==="loadJob"){
     if(runState||state.v!=="task")return;
     return rerun6(JSON.parse(new TextDecoder().decode(buf)));
    }
    const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",buf)),x=>x.toString(16).padStart(2,"0")).join("");
    if(digest!==D.meta.privatePanel)throw Error("逐股样本摘要不符");
    if(runState||state.v!=="task")return;
    privateData=JSON.parse(new TextDecoder().decode(buf));unit6="stock"
   }else return;
   events6=[];result6=null;render()
  }catch(err){error6(err)}
 };
 $("log6").onclick=e=>{if(e.target.dataset.repeat!==undefined&&!runState)rerun6(log6[+e.target.dataset.repeat])};
 if(privateData)$("switchPanel").onclick=()=>{if(!runState){unit6=unit6==="basket"?"stock":"basket";events6=[];result6=null;render()}}
}
