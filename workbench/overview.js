const pairs6e={"LM-RM":"加记忆后，模型能否胜过规则？","LM-L":"历史经验对模型有多大帮助？","RM-R":"历史经验对规则有多大帮助？","L-R":"无记忆时，模型能否胜过规则？"};
let day6e=81,all6e=false;
function caseURL(seed,arm){return "#v=cases&seed="+encodeURIComponent(seed)+"&arm="+arm}
function curve6e(arm,fee){
 const s=D.study62.results[arm];
 let net=0,peak=0,dd=0;
 const days=s.days.map(d=>{
   const daily=d.gross-fee*d.traded;
   net+=daily;peak=Math.max(peak,net);dd=Math.max(dd,peak-net);
   return {...d,daily,net}
 });
 return {arm,days,net,dd}
}
function coordinates6e(x,y){
 const levels=[0,...x.days.map(d=>d.net),...y.days.map(d=>d.net)];
 const low=Math.floor(Math.min(...levels)/100)*100, high=Math.ceil(Math.max(...levels)/100)*100;
 const px=i=>56+i*692/81,py=v=>20+(high-v)*224/(high-low||1);
 return {px,py,low,high}
}
function plot6e(x,y){
 const {px,py,low,high}=coordinates6e(x,y);
 const path=(q,c,dash)=>`<polyline points="${q.days.map((d,i)=>px(i)+","+py(d.net)).join(" ")}" fill="none" stroke="${c}" stroke-width="3" stroke-dasharray="${dash}" stroke-linejoin="round"/>`;
 return `<svg id="plot6e" viewBox="0 0 770 280" role="img" aria-label="两个策略的累计净收益，单位基点">
 ${Array.from({length:1+(high-low)/100},(_,i)=>low+100*i).map(t=>`<path d="M56 ${py(t)}H748" stroke="#dae5e1"/><text x="46" y="${py(t)+5}" text-anchor="end">${t}</text>`).join("")}
 <path d="M56 ${py(0)}H748" stroke="#acbdb8" stroke-dasharray="3 3"/>
 ${path(y,"#775fa7","7 4")}${path(x,"#007663","none")}
 ${[0,20,40,60,81].map(i=>`<text x="${px(i)}" text-anchor="middle" y="269">${x.days[i].valuation.slice(5)}</text>`).join("")}
 <g id="guide6e"></g></svg>`
}
function home6e(){
 const [a,b]=state.pair.split("-"),fee=+state.fee;
 const x=curve6e(a,fee),y=curve6e(b,fee),summary=D.review6e[state.pair],ci=summary.intervals["10"];
 const keys=["RM","LM","R","L","base"];
 const effects=Object.entries(D.study62.cases).map(([k,v])=>[k,v[a].delta-v[b].delta]).sort((r,s)=>Math.abs(s[1])-Math.abs(r[1]));
 const max=Math.max(...effects.map(d=>Math.abs(d[1])));
 const comp=`${arms[a]} − ${arms[b]}`;
 return `<div class="row title"><div><div class="eyebrow">实验 A　 /　沪深300　 ·　 2025 年留出期</div><h1>因子进化带来了多少收益？</h1></div>
 <div class="tabs">${typeof location==='undefined'||location.protocol==='file:'||location.protocol==='https:'?'<a class="btn" href="research/7e/index.html">长仓组合与成本 →</a>':''}<a class="btn" href="#v=cases&seed=CN03&arm=LM">逐代看 CN03 →</a><a class="btn strong" href="#v=task">＋　启动新研究</a></div></div>
 <div class="scope6e"><span>36 个父本</span><span>每组 216 个候选</span><span>三代进化</span><span>82 个留出日</span><span>五日调仓</span><span>历史多空模拟</span></div>
 <a class="highlight7" href="#v=pnl&pool=hs300&m=joint&s=gate&w=25&fee=5"><span><b>组合实验　·　程序与模型协同搜索</b><br>沪深300　/　696 个信号日　/　25% 替代仓</span><span><b>+26.56%</b><br>累计模拟净收益</span><span><b>+26.47 bp</b><br>相对同仓位程序组</span><strong>查看收益归因 ↗</strong></a>
  <div class="grid6e"><div class="panel first6e"><div class="row"><h2>累计净收益 <small> / bp</small></h2><button id="csv6e">↓ 两组日账</button></div>
 <div class="query6e">${opt("比较","pair",pairs6e)}${opt("每边费用","fee",{"0":"0 bp","5":"5 bp","10":"10 bp","15":"15 bp"})}</div>
 <div class="legend6e"><b>━　${arms[a]}　${signed(x.net)}</b><b>┄　${arms[b]}　${signed(y.net)}</b></div>
 ${plot6e(x,y)}
 <input aria-label="逐日核对累计净收益" type="range" min="0" max="81" value="${day6e}" id="date6e">
 <div id="daily6e" class="row"></div>
 <p class="small">按估值日显示。移动图上指针或拖动滑块查看当日数据。${fee===5?"净收益按独立子账户逐日等权合成。":"仅重计已成交路径的费用，保留原审核与选式。"}</p></div>
 <aside><section class="panel result6e"><div class="eyebrow">期末收益差　/　${comp}</div>
 <div class="big6e">${value(x.net-y.net)} <small>bp</small></div>
 <p>${arms[a]}的最大回撤比${arms[b]}${x.dd>y.dd?"高":"低"} ${num(Math.abs(x.dd-y.dd))} bp。</p>
 <small>${fee===5?`配对区块重采样 95% 区间 [${num(ci[0])}, ${num(ci[1])}] bp。区间跨零，收益排名存在不确定性。`:"费用敏感性情景。区间与逐股案例保留 5 bp 原实验口径。"}</small></section>
 <section class="panel table6e"><div class="row"><h2>全部组合</h2><small>每边 ${fee} bp</small></div>
 ${table(["方法","净 bp","回撤 bp"],keys.map(k=>curve6e(k,fee)).sort((a,b)=>b.net-a.net).map(d=>`<tr><td>${arms[d.arm]||"不进化"}</td><td>${value(d.net)}</td><td>${num(d.dd)}</td></tr>`).join(""))}</section></aside></div>
 <section class="panel"><div class="row"><div><h2>哪些父本拉开了差距？</h2><small>${comp}　·　固定每边 5 bp　·　单个父本净差除以 36 得到组合贡献</small></div><button id="more6e">${all6e?"收起":"查看全部 36 个"}</button></div>
 <div class="casegrid6e">${effects.slice(0,all6e?36:6).map(([k,d])=>`<a href="${caseURL(k,a)}"><b>${k}</b><span class="track6e"><i style="width:${50*Math.abs(d)/max}%;${d>=0?"left:50%":"right:50%;background:#bc6345"}"></i></span>${value(d)} <small>↗</small></a>`).join("")}</div>
 <p>${summary.wins} 个父本改善，${summary.losses} 个退步，${36-summary.wins-summary.losses} 个持平。点击父本，查看每代的候选、经验和最终审核。</p></section>
 <details class="panel"><summary>实验设计与复算边界</summary>
 <p>每个父本独立训练 100 日，审核 55 日，留出 82 日，段间各空 2 日。历史经验来自 2024 年。T+1 开盘交易，T+2 估值，费用按模拟成交扣除。未计借券、利息、冲击和期末清仓。</p>
 <p>原始组合为 36 个父本的等权合成。4 组使用相同候选预算，每代两个结构，三代最高分者单独审核。此处按日对两组净差用 10 日循环区块重采样 5,000 次。模型每个条件仅生成一轮，历史数据已多次查看。</p>
 <p>逐股回放使用归档结果。新研究默认在 20 个聚合篮子上计算。<a href="#v=audit">实验 B 的 5G 组合归因 ↗</a> 使用另一套账户。</p></details>`
}
function bindHome6e(){
 const [a,b]=state.pair.split("-"),x=curve6e(a,+state.fee),y=curve6e(b,+state.fee),{px,py}=coordinates6e(x,y);
 const slide=i=>{
   day6e=Math.max(0,Math.min(i,81));
   const l=x.days[day6e],r=y.days[day6e],u=px(day6e);
   $("date6e").value=day6e;
   $("guide6e").innerHTML=`<path d="M${u} 20V244" stroke="#97aba6"/><circle cx="${u}" cy="${py(l.net)}" r="5" fill="#007663"/><circle cx="${u}" cy="${py(r.net)}" r="4" fill="#775fa7"/>`;
   $("daily6e").innerHTML=`<b>${l.valuation}</b><span>${arms[a]}　${signed(l.net)}</span><span>${arms[b]}　${signed(r.net)}</span><span>累计差　${value(l.net-r.net)} bp</span>`
 };
 slide(day6e);
 $("date6e").oninput=e=>slide(+e.target.value);
 $("plot6e").onpointermove=e=>{const box=e.currentTarget.getBoundingClientRect();slide(Math.round(((e.clientX-box.left)*770/box.width-56)*81/692))};
 $("more6e").onclick=()=>{all6e=!all6e;render();$("more6e").focus({preventScroll:true})};
 $("csv6e").onclick=()=>download("paired-"+a+"-"+b+"-"+state.fee+"bp.csv",["signal,valuation,fee_bp,"+a+"_daily,"+b+"_daily,"+a+"_cum,"+b+"_cum,difference_cum",...x.days.map((d,i)=>[d.signal,d.valuation,state.fee,d.daily,y.days[i].daily,d.net,y.days[i].net,d.net-y.days[i].net].join(","))].join("\n"),"text/csv")
}
