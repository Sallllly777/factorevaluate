"use strict";
const $=id=>document.getElementById(id), D=JSON.parse($("dataset").textContent);
const arms={R:"规则",RM:"规则 + 记忆",L:"模型",LM:"模型 + 记忆"};
const op={neutral:"四风格中性化",attenuate:"半中性化",reverse:"截面反向",innovation:"偏离 15 日均值",decay5:"5 日线性衰减",decay15:"15 日线性衰减",contrarian:"混入短期反转",liquid:"流动性缩放"};
const desc={neutral:"剔除市值、市场敏感度、波动与成交额四项风格的线性暴露。",attenuate:"将中性化残差与原始中心化信号等权合成。",reverse:"将父代信号方向反转。",innovation:"从当前值扣除过去 15 日均值。",decay5:"按时间线性加权最近 5 日信号。",decay15:"按时间线性加权最近 15 日信号。",contrarian:"保留 70% 父代信号，混入 30% 五日收益反向排名。",liquid:"用成交额截面排名缩放中心化信号。"};
const defect={exposure:"风险暴露超限",weak:"收益偏弱",decay:"近期衰减",turnover:"换手偏高",drawdown:"回撤超限",healthy:"通过诊断"};
const reject={below_buffer:"落后缓冲基准",no_gain:"收益或增量未过线",vol20:"波动暴露超限",dd:"回撤超限",margin:"审核余量不足",minority:"分段胜率不足"};
const modes={joint:"协同搜索",rule:"程序双席",llm:"模型提案",memory:"5F 经验模型",explore:"强化探索",cached:"历史协同",one:"程序单席"};
const policies={gate:"晋升门槛",fixed:"固定筛选",fast:"快速更新"},methods={loss:"底仓亏损日",stable:"三段稳定性",short:"近期表现"};
const sources={anchor:"动量基准",program:"本地程序",archive:"5F 存档",model_a:"模型 A",model_b:"模型 B"};
const pools={hs300:"沪深300",old400:"原 400 股",mid400:"新增 401–800",tail400:"新增 801–1200"};
const fam=["动量基准","价格延续","超调反转","下行不对称","波动收缩","趋势质量"];
const tabs={overview:"实验结果",cases:"逐股回放",task:"新研究",line:"因子谱系",memory:"经验检索",search:"协同搜索",pnl:"组合验证",audit:'归因与风险',about:'实验档案' };
const periods=[...new Set(D.chains.map(c=>c.period))], ctx=Object.keys(D.contexts);
const defaults={v:'overview',pair:'LM-RM',seed:'CN03',arm:'LM',draw:'mean',drill:'26-08' ,p:"25-02",a:"LM",g:"2",t:"26-08",r:"0",m:"joint",s:"gate",pool:"hs300",w:"10",fee:"5",kind:"all",filter:"all"};
let state,guide;
const tour=[
 ["失效诊断","CN02 的风险暴露超限。第一代修复降低了暴露，也付出了收益代价。",{g:"1"}],
 ["经验改变了什么？","对照 L 与 LM。追溯 24H1-04 的同父本记录，分辨历史信息和当期反馈。",{g:"2"}],
 ["末代能否上线？","第三代日均改善，但仍低于缓冲基准。看看拒绝后错过的试仓收益。",{g:"3"}],
 ["退回第一代","CN06 只有第一代通过，正式相对损益为负。回滚到前代也有代价。",{p:"24H2-06",g:"3"}],
 ["模型如何补位？","切换到独立的 5G 实验。第一轮采样中，模型 A 获得了组合席位。",{v:"search"}],
 ["方法误切换","同一批候选，快速更新选中了波动收缩。比较三种方法的决定与结果。",{v:"search",t:"25-08",s:"fast"}],
 ["检验整体收益","检查三次平均结果，切换股票池与费用。新增股票池减亏后仍有亏损。",{v:"pnl"}]
];
function esc(x){return String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;")}
function link(patch={},fresh=false){
 const x={...(fresh?defaults:state),...patch};delete x.tour;
 return "#"+new URLSearchParams(Object.entries(x).filter(([k,v])=>String(v)!==defaults[k])).toString()
}
function norm(){
 const q=new URLSearchParams(location.hash.slice(1)), idx=Number(q.get("tour"));
 guide=Number.isInteger(idx)&&idx>=1&&idx<=tour.length?idx:0;
 let v={...defaults,...(guide?{v:'line',...tour[guide-1][2]}:Object.fromEntries(q))};
 const safe={pair:Object.keys(pairs6e),seed:Object.keys(D.study62.cases),arm:Object.keys(arms),draw:['mean','0','1','2'],drill:Object.keys(D.periods[Object.keys(pools).includes(v.pool)?v.pool:'hs300'].anchor10),v:Object.keys(tabs),p:periods,a:Object.keys(arms),g:["1","2","3"],t:ctx,r:["0","1","2"],m:Object.keys(modes),s:Object.keys(policies),pool:Object.keys(pools),w:["10","25"],fee:["0","5","10","15"],kind:["all","old","current"],filter:["all","pos","neg"]};
 if(!safe.v.includes(v.v))v.v="task";
 state=Object.fromEntries(Object.entries(safe).map(([k,allowed])=>[k,allowed.includes(v[k])?v[k]:defaults[k]]));
 state.g=String(Math.min(+state.g,chain().steps.length));
}
const chain=()=>D.chains.find(x=>x.period===state.p&&x.arm===state.a);
const num=(x,d=2)=>(Math.abs(+x)<1e-9?0:Number(x)).toFixed(d), signed=(x,d=2)=>(+x>1e-9?"+":"")+num(x,d);
const tone=x=>+x< -1e-9?"neg":+x>1e-9?"pos":"";
const value=(x,d=2)=>`<span class="mono ${tone(x)}">${signed(x,d)}</span>`;
const tag=(name,c="")=>`<span class="tag ${c}">${name}</span>`;
const metric=(name,x)=>`<div class="metric"><small>${name}</small><b>${x}</b></div>`;
const table=(headers,body)=>`<div class="scroll"><table><thead><tr>${headers.map(x=>`<th>${x}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
const opt=(name,k,vals)=>`<label>${name}<select data-key="${k}">${Object.entries(vals).map(([id,txt])=>`<option value="${id}" ${state[k]===id?"selected":""}>${txt}</option>`).join("")}</select></label>`;
const choices=xs=>Object.fromEntries(xs.map(x=>[x,x]));
function title(k,h){return `<div class="row title"><div><div class="eyebrow">${k}</div><h1>${h}</h1></div><div class="tabs"><button id="export">↓ 导出记录</button><a class="btn strong" href="#tour=1">▷　课堂演示</a></div></div>`}
function reason(s){
 let a=s.action;
 const reasons=[a.reject,a.veto].filter(Boolean).join("|").split("|").filter(Boolean).map(r=>reject[r]||esc(r));
 return a.deployed==="True"?"通过审核，进入模拟组合":reasons.length?reasons.join(" · "):a.elite==="True"?"精英未获最终席位":"未进入精英集"
}
function memoryTable(list){
 if(!list.length)return '<p class="muted">此步没有检索记录。第一代依赖当期诊断，无记忆组不读取历史效果。</p>';
 return table(["来源期","来源结构 ↗","净差 / 日","胜段比"],list.map(e=>`<tr><td>${e.current==="True"?tag("当期"):e.source_period}</td><td><a href="${link({v:"line",p:e.source_period,a:e.arm,g:e.fromGen})}"><code>${esc(e.source)}</code></a></td><td class="num">${value(e.net_change,3)}</td><td class="num">${num(100*e.positive_fraction,0)}%</td></tr>`).join(""))
}
function line(){
 const c=chain(),step=c.steps[+state.g-1],a=step.action;
 const peers=D.chains.filter(x=>x.period===state.p);
 const mem=step.memory,old=mem.filter(e=>e.current==="False"),model=c.arm.startsWith("L");
 const alt=peers.find(d=>d.arm===(model?"L":"R")),other=peers.find(d=>d.arm===(model?"LM":"RM"));
 const l=alt.steps[1].operation,r=other.steps[1].operation;
 return title("5C.4　/　自主研究回放","因子如何逐代修复？")+`
 <section class="panel"><div class="row"><div class="identity"><b>${c.seed}</b>${tag(defect[c.defect],"warm")}<code>${esc(c.formula)}</code></div>
 <div class="filters">${opt("研究期","p",Object.fromEntries(D.chains.filter(d=>d.arm==="LM").map(d=>[d.period,d.period+" · "+d.seed])))}${opt("研究组","a",arms)}</div></div>
 <div class="timeline"><div class="step"><div class="row"><small>G0　种子</small>${tag("诊断")}</div><h2>${c.seed} · 父本</h2><code>${defect[c.defect]}</code><div class="bottom">11 个可编辑父本中选出</div></div>
 ${c.steps.map(s=>`<span class="arrow">→</span><a class="step ${s===step?"chosen":""}" href="${link({g:s.generation})}"><div class="row"><small>G${s.generation}　${s.generation==="2"&&model?"模型决策":"程序决策"}</small>${tag(s.action.deployed==="True"?"入选":s.elite==="True"?"精英":"未入选",s.action.deployed==="True"?"":"violet")}</div><h2>${op[s.operation]}</h2><code>${s.operation} · ${defect[s.remaining_defect]}</code><div class="bottom">修复　${value(s.repair_bp_day,3)} bp/日</div></a>`).join("")}</div>
 <div class="callout"><b>${c.deploy?"采用 "+esc(c.deploy):"保留换仓缓冲基准"}</b>　${c.rollback==="True"?"后代未能取代已入选的前代。":""}本期正式组合相对基准 ${value(c.delta)} bp。${c.steps.length===2?"本组提前结束于第二代。":""} 点击任一代查看当时的选择依据。</div></section>
 <div class="split"><section class="panel"><div class="row"><h2>G${step.generation}　${op[step.operation]}</h2>${tag(step.generation==="2"&&model?"DeepSeek Flash":"程序规则","violet")}</div>
 <p><code>${esc(step.source)} → ${esc(step.operation)}</code></p><p>${desc[step.operation]}再做截面排名。</p>
 <div class="metrics">${metric("净差变化 · bp/日",value(step.repair_bp_day,3))}${metric("最大风格增量变化",signed(step.risk_change,3))}${metric("成交比例变化 · pp",signed(100*step.turn_change))}</div>
 <p class="small">相对直接父本的训练变化。风险和成交比例下降通常更理想。</p>
 <div class="line"><strong>审核</strong>　${reason(step)}</div>
 <p>对缓冲基准的训练净差 ${value(a.edge,3)} bp/日。</p>
 <details><summary>揭示事后试仓结果</summary><p>独立试仓对父本 ${value(a.delta_parent)} bp，对缓冲 ${value(a.delta_buffer)} bp。未参与当时筛选，不能累加到正式组合。</p></details></section>
 <section class="panel"><div class="row"><h2>经验从哪里来？</h2><a href="${link({v:"memory"})}">检索全部 496 条 ↗</a></div>
 <p class="muted">当期 ${mem.length-old.length} 条　·　历史 ${old.length} 条　·　点击结构回到来源代</p>${memoryTable(mem)}
 <p class="small">训练期净差单位为 bp/日。胜段比按最近三个 40 日区间计算。</p></section></div>
 <section class="panel"><h2>同一个父本，四组如何分叉？</h2><div class="compare">${peers.map(d=>`<a class="${d.arm===c.arm?"on":""}" href="${link({a:d.arm})}"><small>${d.arm}　${arms[d.arm]}</small><h3>G2 · ${op[d.steps[1].operation]}</h3><p><code>${esc(d.steps.at(-1).child)}</code></p><p>正式增量 ${value(d.delta)} bp</p></a>`).join("")}</div><p>${model?"模型":"规则"}在第二代${l===r?"有无记忆均选择"+op[l]:"无记忆时选"+op[l]+"，加入经验后选"+op[r]}。检索记录能验证输入和选项的变化，不能确定某一条经验单独造成了选择变化。</p></section>`
}
const history=D.chains.flatMap(c=>c.steps.flatMap(s=>s.memory.map(e=>({...e,to:s.child,seed:c.seed}))));
function memory(){
 return title("5C.4　/　经验索引","哪些历史实验被再次使用？")+`<section class="panel"><div class="filters"><input id="query" class="wide" placeholder="搜索因子、操作或研究期，如 CN02" aria-label="经验关键词">${opt("来源","kind",{all:"全部",old:"仅历史",current:"仅当期"})}${opt("净差","filter",{all:"全部",pos:"改善",neg:"恶化"})}<span id="count"></span></div><p class="small">点击左侧回到经验产生时，点击右侧查看它后来参与了哪项决策。浏览器筛选只查询既有记录。</p><div id="matches"></div></section>`
}
function filterMemory(q){
 const list=history.filter(e=>[e.source,e.to,e.period,e.source_period,e.arm].join(" ").toLowerCase().includes(q.trim().toLowerCase())&&(state.kind==="all"||(e.current==="True")===(state.kind==="current"))&&(state.filter==="all"||(state.filter==="pos"?+e.net_change>0:+e.net_change<0)));
 filtered=list;
 $("count").textContent=list.length+" / "+history.length+" 条";
 $("matches").innerHTML=table(["来源期","历史结构 ↗","净差 bp/日","风格变化","成交变化 pp","引用组","引用期","使用经验的子代 ↗"],list.map(e=>`<tr><td>${e.source_period}</td><td><a href="${link({v:"line",p:e.source_period,a:e.arm,g:e.fromGen})}"><code>${esc(e.source)}</code></a></td><td class="num">${value(e.net_change,3)}</td><td class="num">${signed(e.risk_change,3)}</td><td class="num">${signed(100*e.turn_change)}</td><td>${e.arm}</td><td>${e.period}</td><td><a href="${link({v:"line",p:e.period,a:e.arm,g:e.generation})}">G${e.generation} · <code>${esc(e.to)}</code></a></td></tr>`).join(""))||"";
}

const weightSelect=()=>opt("替代仓","w",{"10":"10%","25":"25%"});
const rep=()=>["joint","llm","explore"].includes(state.m)?state.r:"-1";
const ref=pool=>pool==="old400"?"memory":"rule";
function returns(pool,m,s,w,fee,r="mean"){
 const keys=D.mapping.filter(x=>x.mode===m&&x.policy===s&&x.weight===w&&(r==="mean"||x.rep===r));
 const agg={};
 for(const x of keys)for(const [t,[gross,traded]] of Object.entries(D.periods[pool][x.arm])){
  agg[t]=(agg[t]||0)+(gross-traded*fee)/keys.length;
 }
 return agg;
}
const sum=x=>Object.values(x).reduce((a,b)=>a+b,0);
function decision(s=state.s){
 return D.decisions.find(d=>d.mode===state.m&&d.t===state.t&&d.rep===rep()&&d.policy===s)
}
function search(){
 const {m,r,t,w}=state,x=D.contexts[t],d=decision(),policy=state.s;
 const pnl=s=>returns("hs300",m,s,w,5,rep())[t];
 const base=returns("hs300","rule","fixed",w,5)[t],chosen=d.selected,options=[{source:"anchor",formula:"anchor",eligible:"True",review:null,forward_vs_anchor:0},...d.options];
 const diag=["底仓近 20 日","底仓近 120 日","交易费用","市场下跌日","市场上涨日","与市场相关","与动量相关","底仓亏损时动量","离散度变化 %"];
 return title("5G　/　替代仓研究","从失效诊断到组合决策")+`<section class="panel"><div class="filters">${opt("决策期","t",Object.fromEntries(ctx.map(k=>[k,k+" · "+D.contexts[k].day])))}${opt("搜索","m",modes)}${rep()==="-1"?"":opt("生成","r",{"0":"第 1 次","1":"第 2 次","2":"第 3 次"})}${opt("筛选","s",policies)}${weightSelect()}</div><p class="small">沪深300 · 16 个暂停研究期，首期共用动量。其余 20 期沿用原策略。期号为实验编号，实际日期见选择框。每边 5 bp。</p></section>
 <div class="split"><section class="panel"><div class="row"><h2>01　底仓出现了什么问题？</h2>${tag("已知至 "+x.known)}</div>
 <div class="metrics">${x.diag.map((n,i)=>metric(diag[i],signed(n,i===5||i===6?3:2))).join("")}</div>
 <p class="small">底仓与动量收益、成交费按 bp/日。两项相关系数无单位。失效诊断和候选评分只读已知数据。</p></section>
 <section class="panel"><div class="row"><h2>02　调用哪些已结算经验？</h2>${tag(rep()==="-1"?"共享背景":x.priority?"优先探索 · "+fam[x.priority]:"首期沿用动量")}</div>
 ${x.memory.length?table(["5F 机制","次数","对动量 bp/日","胜率"],x.memory.map(([k,n,b,f])=>`<tr><td>${fam[k]}</td><td>${n}</td><td>${value(b,3)}</td><td>${num(f*100,1)}%</td></tr>`).join("")):'<p>暂无已结算机制记录。</p>'}
 <details><summary>查看 ${x.evidence.length} 条 5F 试验的可见前缀</summary>${table(["期号 / 公式","最晚估值","日数","日均差"],x.evidence.map(e=>`<tr><td>${e.period} · <code>${esc(e.formula)}</code></td><td>${e.last}</td><td>${e.days}</td><td>${value(e.gain,3)}</td></tr>`).join(""))}</details><p class="small">新模型按历史增量和探索次数分配机制。程序对照不使用这份提示。</p></section></div>
 <section class="panel"><div class="row"><h2>03　谁拿到了研究席位？</h2>${tag(d.used+" / 3 席")}</div>
 ${rep()==="-1"||!x.priority?"":Object.keys(d.offered).length?`<p>通过语法检查　${Object.entries(d.offered).map(([k,v])=>`<code>${k.toUpperCase()}　${esc(v)}</code>`).join("　·　")}</p>`:`<p>本次没有合法模型公式。${m==="llm"?"保留动量。":"由程序补位。"}</p>`}
 ${table(["来源","入围结构","历史日均净 bp","资格","最终选择"],options.map(o=>`<tr class="${o.formula===chosen?"highlight":""}"><td>${sources[o.source]}</td><td><code>${o.formula==="anchor"?"动量基准":esc(o.formula)}</code></td><td>${o.review===null?"—":value(o.review)}</td><td>${o.eligible==="True"?"合格":"过滤"}</td><td>${o.formula===chosen?tag("采用"):"—"}</td></tr>`).join(""))}
 <p class="small">协同组先按结构稀缺性和机制互补分配席位。候选需具备覆盖度和波动，且与动量的绝对相似度低于 0.98。历史均值仅供诊断，实际按所选方法评分。</p></section>
 <section class="panel"><h2>04　同一批候选，换方法会怎样？</h2>
 ${table(["方法","评分依据","选择","本期组合净 bp","相对程序固定 bp"],Object.entries(policies).map(([s,name])=>{const o=decision(s);return `<tr class="${s===policy?"highlight":""}"><td><a href="${link({s})}">${name}</a></td><td>${methods[o.method]}</td><td><code>${esc(o.selected)}</code></td><td>${value(pnl(s))}</td><td>${value(pnl(s)-base)}</td></tr>`}).join(""))}
 <p>稳定性与近期法分别积累了 ${d.stable_obs}、${d.short_obs} 次可用分歧。晋升至少需 3 次，胜率 ≥ 2/3，日均增量减一个标准误须高于 1 bp。${decision("gate").event==="retain"?"本期保留默认方法。":""}</p>
 <p class="small">模拟账户跨期持仓，单期损益也受之前的交易影响。对照采用相同仓位的程序固定组。</p><details><summary>揭示候选的事后独立试仓损益</summary>${options.map(o=>`<p>${sources[o.source]} 相对动量 ${value(o.forward_vs_anchor)} bp</p>`).join("")}<p>独立试仓未按替代仓比例缩放，不能当作组合增量。</p></details><p><a href="${link({v:"pnl",pool:"hs300",fee:"5"})}">查看跨期组合与全部生成均值 →</a></p></section>`
}
function chart(a,b){
 const keys=Object.keys(a).sort(),path=x=>{let n=0;return [0,...keys.map(t=>n+=x[t])]};
 const A=path(a),B=path(b),min=Math.min(...A,...B),max=Math.max(...A,...B);
 const X=i=>68+i*835/keys.length,Y=n=>202-180*(n-min)/(max-min||1);
 let svg=[0,.25,.5,.75,1].map(z=>{let n=min+(max-min)*z;return `<line x1="68" x2="903" y1="${Y(n)}" y2="${Y(n)}" stroke="#dae4e0"/><text x="59" y="${Y(n)+4}" fill="#627675" text-anchor="end" font-size="13">${num(n,0)}</text>`}).join("");
 for(const [p,color,width] of [[B,"#ce8946",4],[A,"#007866",2.6]]){
  svg+=`<polyline points="${p.map((y,i)=>X(i)+","+Y(y)).join(" ")}" fill="none" stroke="${color}" stroke-width="${width}"/>`;
  svg+=p.slice(1).map((n,i)=>`<circle cx="${X(i+1)}" cy="${Y(n)}" r="3" fill="${color}"><title>${keys[i]}　${num(n)} bp</title></circle>`).join("");
 }
 return `<svg class="chart" viewBox="0 0 938 242" role="img" aria-label="按研究期累计净收益，单位基点">${svg}${keys.map((k,i)=>i%Math.ceil(keys.length/7)===0||i===keys.length-1?`<text x="${X(i+1)}" y="229" text-anchor="middle" font-size="13" fill="#627675">${k}</text>`:"").join("")}</svg>`
}
function pnl(){
 const {pool,w,m,s,fee}=state;
 const run=p=>returns(p,m,s,w,fee),bench=p=>returns(p,ref(p),"fixed",w,fee);
 const a=run(pool),b=bench(pool),net=sum(a),base=sum(b),rec=D.summary.find(x=>x.mode===m&&x.policy===s&&x.w===w&&x.sample===pool);
 return title("5G　/　同预算对照","研究改变了多少组合收益？")+`<section class="panel"><div class="filters">${opt("样本","pool",pools)}${weightSelect()}${opt("每边费用","fee",{"0":"0 bp","5":"5 bp","10":"10 bp","15":"15 bp"})}${opt("搜索","m",modes)}${opt("筛选","s",policies)}</div>
 <div class="metrics">${metric("累计净收益 · bp",num(net))}${metric("同池对照 · bp",num(base))}${metric("累计增量 · bp",value(net-base))}</div>
 <div class="row"><b>${pools[pool]} · ${pool==="hs300"?"696 日全组合":"358 日替代仓"}</b><div>${tag("━ "+modes[m]+" · "+rec.draws+" 次")}　${tag("━ "+modes[ref(pool)]+"固定","warm")}</div></div>
 ${chart(a,b)}<p class="small">期末累计 bp，按固定本金相加。多次生成取日均值。费用变化仅重计原成交额，持仓不变。曲线重合代表差距小，逐期差额见下表。</p>
 ${rec.draws==="3"?`<div class="metrics">${["0","1","2"].map(r=>metric("第 "+(+r+1)+" 次 · bp",num(sum(returns(pool,m,s,w,fee,r))))).join("")}</div>`:""}
 <details><summary>逐期损益与决策来源</summary>${table(["期号","当期净 bp","对照净 bp","差值","决策"],Object.keys(a).sort().map(t=>`<tr><td>${t}</td><td>${value(a[t])}</td><td>${value(b[t])}</td><td>${value(a[t]-b[t])}</td><td>${ctx.includes(t)?`<a href="${link({v:"search",t})}">查看沪深300选式 ↗</a>`:"沿用原策略"}</td></tr>`).join(""))}</details></section>
 <section class="panel"><h2>同一组参数能否跨股票池迁移？</h2>${table(["样本","口径","净收益 bp","对照 bp","增量 bp"],Object.entries(pools).map(([p,n])=>`<tr class="${p===pool?"highlight":""}"><td><a href="${link({pool:p})}">${n}</a></td><td>${p==="hs300"?"全组合":"仅替代仓"}</td><td>${value(sum(run(p)))}</td><td>${value(sum(bench(p)))}</td><td>${value(sum(run(p))-sum(bench(p)))}</td></tr>`).join(""))}
 <p class="callout">2024 年初至 2026-11-26，新增股票池从 2025-06-06 起与原样本同期，不能相加或当作未来年份。未计借券、冲击、利息与折末清算。生成重复共用同一行情。</p>
 ${m==="joint"&&s==="gate"&&fee==="5"&&pool==="hs300"?D.paired.filter(x=>x.sample===pool&&x.w===w&&x.method==="joint_gate"&&x.control==="rule_fixed").map(x=>`<p>20 日区块配对重采样 5,000 次，增量 95% 区间 [${num(x.low)}, ${num(x.high)}] bp，剔除最佳一期后为 ${value(x.without_best)} bp。</p>`).join(""):""}</section>`
}

function about(){
 return title("6A　/　证据与版本","从仓库到课堂复算")+`<div class="split"><section class="panel"><h2>七步课堂演示</h2>${tour.map(([k,h],i)=>`<a href="#tour=${i+1}" class="case"><b>0${i+1}　${k} →</b><p>${h}</p></a>`).join("")}</section>
 <section class="panel"><h2>可复现实验</h2>${Object.entries(D.meta.registry.experiments).map(([k,v])=>`<div class="line"><b>${k}　${v.title}</b><p>${v.scope}</p><p class="small">${v.unit} · ${v.parent}</p></div>`).join("")}
 <p>5C.4 展示受限编辑的父子谱系，5G 展示独立生成的互补因子。两者使用不同的样本、账户及基准。</p>
 <p>6D.2 逐股四组对照共 216 次模型请求，按用量应计 ¥${num(D.study62.results.L.cost+D.study62.results.LM.cost,8)}，实付待核。返回新研究可查 144 条路径。</p>
 <p>5G 实际调用 ${D.billing.calls} 次，${D.billing.valid} 次返回合法结构。回执应计 ¥${D.billing.tariff_cny}，现金实付待核，未计入交易损益。</p>
 <h3>仓库根目录 · Python 3.10+</h3><p><code>python -B lab.py verify</code></p><p><code>python -B lab.py run --experiment 5C.4 --lineage 25-02 --arm LM</code></p>
 <p>谱系、搜索与组合页面均可导出本次配置。将导出的记录保存为 record.json 后运行</p><p><code>python -B lab.py run --config record.json</code></p>
 <p class="small">仅使用归档账本，无需网络、券商或模型密钥。完整行情重建需本机档案。</p>
 ${["archive","data","code"].map((k,i)=>`<div class="line"><small>${["模块五冻结摘要","公开证据版本","工作台版本"][i]}</small><p><code>${D.meta[k]}</code></p></div>`).join("")}</section></div>`
}
function record(){
 const {v,p,a,g,m,s,t,pool,w,fee}=state;
 const config={schema:1,experiment:["line","memory"].includes(v)?"5C.4":"5G",sample:v==="search"?"hs300":pool,weight:+w,fee:v==="search"?5:+fee,mode:m,policy:s,rep:v==='search'?rep():v==='audit'&&rep()!=='-1'?state.draw:'mean' ,period:t,lineage:p,arm:a,generation:+g};
 return {config,view:v,analytics:v==='audit'?account(state):undefined,route:link(),provenance:D.meta,decision:v==="search"?decision():v==="line"?chain():undefined,results:v==="pnl"?returns(pool,m,s,w,fee):undefined,records:v==="memory"?filtered:undefined}
}
let filtered=[],keyword="";
function render(){
 norm();
 $("tabs").innerHTML=Object.entries(tabs).map(([v,name])=>`<a href="${link({v},v!==state.v)}" class="${v===state.v?"active":""}">${name}</a>`).join("");
 $("tour").innerHTML=guide?`<div class="row tourbar"><div><strong>${guide} / ${tour.length}　${tour[guide-1][0]}</strong><p>${tour[guide-1][1]}</p></div><div class="tabs">${guide>1?`<a class="btn" href="#tour=${guide-1}">上一步</a>`:""}${guide<tour.length?`<a class="btn strong" href="#tour=${guide+1}">下一步 →</a>`:""}<a href="${link()}">退出演示</a></div></div>`:"";
 caseSeed62=state.seed;arm62=state.arm;
 $("view").innerHTML=({overview:home6e,cases:caseView62,task:taskView,line,memory,search,pnl,audit:auditPage,about})[state.v]();
 if(state.v==="memory"){$("query").value=keyword;filterMemory(keyword);$("query").oninput=e=>filterMemory(keyword=e.target.value)}
 $("foot").innerHTML=`<div class="row"><span>Factor Evolution　/　${D.meta.version}　·　数据 ${D.meta.data.slice(0,10)}　·　研究模拟，未连接实盘</span><a href="${link({v:"about"})}">版本与复算说明 ↗</a></div>`;
 if(state.v==="task"){bind6();return}
 $("view").onchange=null;$("view").onclick=null;
 if(state.v==="overview")return bindHome6e();
 if(state.v==="cases")return bindCases62();
 if(state.v==="audit"){$("detail").innerHTML=dayTable();$("csv").onclick=()=>ledgerCSV(account(state).days)}
 $("export").onclick=()=>{
 const file=new Blob([JSON.stringify(record(),null,2)],{type:"application/json"});
 const url=URL.createObjectURL(file),a=document.createElement("a");a.href=url;a.download="record.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1500)
 };
}
document.addEventListener("change",e=>{const k=e.target.dataset.key;if(k)location.hash=link({[k]:e.target.value})});
window.addEventListener("hashchange",()=>{const v=state.v;render();if(guide||state.v!==v)window.scrollTo(0,0)});
render();
