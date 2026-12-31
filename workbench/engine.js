// Pure browser research engine. Outcomes are consulted only in the designated segment.
const windows6={train:[48,148],review:[150,205],test:[207,289]};
const actions6=["neutral","attenuate","decay5","decay15","reverse","innovation","contrarian","liquid"];
const factorNames={CN01:"相对换手",CN02:"换手稳定性",CN06:"跌停后恢复",V:"相对成交量",AMT5_60:"短长成交额比",CORD20:"量价相关",WVMA60:"成交量加权波动"};
function validTask(c){
 if(!c||Object.keys(c).length!==6||!D.baskets.factors.includes(c.seed)||![1,2,3].includes(c.depth)||![1,5,10].includes(c.hold)||
    ![0,5,10,15].includes(c.fee)||!["risk","net","cost"].includes(c.goal)||typeof c.memory!=="boolean")throw Error("无效研究配置");
}
function rank6(a){
 const k=[];a.forEach((v,i)=>{if(Number.isFinite(v))k.push(i)});
 k.sort((i,j)=>a[i]-a[j]);const y=a.map(()=>NaN);
 for(let i=0;i<k.length;){
  let j=i+1;while(j<k.length&&a[k[j]]===a[k[i]])j++;
  for(let b=i;b<j;b++)y[k[b]]=(i+j)/k.length-1;
  i=j
 }
 return y
}
function environment6(p){
 const field=k=>p.scores[k].map(row=>rank6(row.map(n=>n<0?NaN:n)));
 const z=p.styles.map(field);
 const risk=z.map(m=>m.map(row=>{
   const rms=Math.sqrt(avg(row,x=>Number.isFinite(x)?x*x:0))||1;
   return row.map(v=>Number.isFinite(v)?v/rms:0)
 }));
 return {field,risk,rev:field("rev"),width:p.width}
}
const dot6=(a,b)=>total(a,(v,i)=>v*b[i]);
function residual6(x,risk){
 const y=x.map(v=>Number.isFinite(v)?v:0),basis=[];
 for(const raw of risk){
  const v=raw.map((n,i)=>Number.isFinite(x[i])?n:0);
  for(const b of basis){
   const coeff=dot6(v,b);for(let i=0;i<v.length;i++)v[i]-=coeff*b[i]
  }
  const norm=Math.sqrt(dot6(v,v));if(norm<1e-8)continue;
  const b=v.map(n=>n/norm),coeff=dot6(y,b);basis.push(b);
  for(let i=0;i<y.length;i++)y[i]-=coeff*b[i]
 }
 return y
}
function edit6(matrix,action,env){
 return matrix.map((row,t)=>{
  const residual=["neutral","attenuate"].includes(action)?residual6(row,env.risk.map(x=>x[t])):null;
  return rank6(row.map((x,i)=>{
   if(!Number.isFinite(x))return NaN;
   if(action==="reverse")return -x;
   if(action==="contrarian")return .7*x+.3*env.rev[t][i];
   if(action==="liquid")return x*(1+.25*env.risk[3][t][i]);
   if(action==="neutral")return residual[i];
   if(action==="attenuate")return .5*(x+residual[i]);
   const n=action==="decay5"?5:15;
   if(t<n-1)return NaN;
   let v=0,w=0;
   for(let j=0;j<n;j++){
    const a=matrix[t-j][i],b=action==="innovation"?1:n-j;
    if(Number.isFinite(a)){v+=a*b;w+=b}
   }
   if(w<n/2)return NaN;
   return action==="innovation"?x-v/w:v/w
  }))
 })
}
function weights6(row){
 const long=total(row,v=>v>0?v:0),short=total(row,v=>v<0?-v:0);
 return row.map(v=>v>0?v/long:v<0?v/short:0)
}
function execute6(old,goal,limits){
 const used=[0,0],add=[0,0];let blocked=0;
 const kept=[],diff=[];
 for(let i=0;i<old.length;i++){
  const x=old[i],flag=limits?limits[i]:3;
  let y=(flag&4)?0:goal[i];
  if((y>x&&!(flag&1))||(y<x&&!(flag&2))){if(Math.abs(y-x)>1e-12)blocked++;y=x}
  const a=x*y>0?Math.sign(x)*Math.min(Math.abs(x),Math.abs(y)):0;
  kept.push(a);diff.push(y-a);used[+(a>0)]+=Math.abs(a);add[+(y>a)]+=Math.abs(y-a)
 }
 const mult=add.map((v,j)=>v?Math.min(1,Math.max(0,1-used[j])/v):0);
 return {held:kept.map((v,i)=>v+diff[i]*mult[+(diff[i]>0)]),blocked}
}
function simulate6(p,env,matrix,c,segment){
 const [start,end]=windows6[segment],days=[];
 let old=Array(p.width).fill(0),empty=0;
 for(let t=start;t<end;t++){
  const row=matrix[t],rebalance=(t-start)%c.hold===0;
  const goal=rebalance?weights6(row):old.map((v,i)=>Number.isFinite(row[i])?v:0);
  if(rebalance&&!goal.some(x=>x))empty++;
  const {held,blocked}=execute6(old,goal,p.permits[t]);
  const traded=total(held,(v,i)=>Math.abs(v-old[i])),gross=dot6(held,p.bp[t]);
  const exposure=Math.max(...env.risk.map(z=>Math.abs(dot6(held,z[t]))));
  days.push({signal:p.dates[t],entry:p.dates[t+1],valuation:p.dates[t+2],gross,traded,blocked,
    cost:c.fee*traded,net:gross-c.fee*traded,exposure,delta:0});
  old=held.map((v,i)=>v*(1+p.bp[t][i]/10000));
  for(const [i,j] of p.convert[t]||[]){old[j]+=old[i];old[i]=0}
 }
 const q=statistics(days),n=days.length;
 const risk=avg(days,r=>r.exposure),turn=q.traded/n,tail=avg(days.slice(-20),d=>d.net);
 const score=q.net/n-(c.goal==="risk"?.55:.18)*q.dd/n-(c.goal==="cost"?4:0)*turn-2*risk;
 return {days,summary:{n,net:q.net,gross:q.gross,fees:q.fees,dd:q.dd,sharpe:q.sharpe,score,risk,turn,tail,empty,
   blocked:total(days,r=>r.blocked),start:days[0].signal,end:days.at(-1).valuation}}
}
function diagnose6(a,c){
 if(a.risk>.65||c.goal==="risk"&&a.risk>.38)return "exposure";
 if(a.turn>.65||c.goal==="cost"&&a.turn>.2)return "turnover";
 if(a.net<0)return "weak";
 if(a.tail<0)return "decay";
 if(a.dd>Math.max(100,a.net))return "drawdown";
 return "healthy"
}
function recall6(c,issue){
 if(!c.memory)return [];
 const hits=[];
 for(const d of D.chains){
  if(d.arm!=="LM"||!d.period.startsWith("24"))continue;
  for(const s of d.steps){
   const same=d.seed===c.seed,relevant=s.initial_defect===issue;
   if(!same&&!relevant)continue;
   hits.push({p:d.period,seed:d.seed,g:s.generation,child:s.child,op:s.operation,issue:s.initial_defect,
    match:2*same+relevant,repair:+s.repair_bp_day,turn:+s.turn_change,risk:+s.risk_change})
  }
 }
 return hits.sort((a,b)=>b.match-a.match||b.p.localeCompare(a.p)).slice(0,6)
}
function plan6(c,issue,used,mem,feedback){
 const order={
  exposure:["neutral","attenuate","decay15"],turnover:["decay5","decay15","attenuate"],
  weak:["reverse","contrarian","innovation"],decay:["contrarian","innovation","reverse"],
  drawdown:["attenuate","neutral","decay15"],healthy:["liquid","decay5","neutral"]
 }[issue];
 return actions6.filter(k=>!used.includes(k)).map(k=>{
   const seen=mem.filter(r=>r.op===k);
   const prior=avg(seen,r=>Math.tanh((r.repair-4*r.risk-5*r.turn)/2));
   const feedbackScore=avg(feedback.filter(r=>r.op===k),r=>Math.tanh(r.gain/4));
   const base=order.includes(k)?1-.28*order.indexOf(k):0;
   const bonus=c.goal==="cost"&&k.startsWith("decay")?.45:0;
   return {op:k,score:base+bonus+prior*.8+feedbackScore*.6,prior,feedbackScore}
 }).sort((a,b)=>b.score-a.score)
}
// A generator yields immediately after each actual training, selection or accounting step.
function* research6(p,c,online=false){
 validTask(c);
 const env=environment6(p),root=env.field(c.seed);
 const fit=matrix=>simulate6(p,env,matrix,c,"train").summary;
 const parent={id:c.seed,path:[],matrix:root,train:fit(root)};
 const nodes=[parent],rounds=[],feedback=[];
 let live=parent;
 yield {stage:"诊断",issue:diagnose6(parent.train,c),train:parent.train};
 for(let gen=1;gen<=c.depth;gen++){
  const issue=diagnose6(live.train,c),memory=recall6(c,issue);
  const rule=plan6(c,issue,live.path,memory,feedback);
  let slate=rule.slice(0,2),receipt=null,fail=[];
  if(online){
   const packet=packet62(c,gen,issue,live,memory,feedback);
   receipt=yield {stage:"实时提案",gen,issue,memory,packet};
   const parsed=slate62(receipt.ideas,rule);
   slate=parsed.out;fail=parsed.fail;
  }
  yield {stage:"检索",gen,issue,memory,slate,receipt,fail,parent:live.id};
  const children=[];
  for(const pick of slate){
   const matrix=pick.ast?eval62(pick.ast,live.matrix,env):edit6(live.matrix,pick.op,env),train=fit(matrix);
   const id=live.id+"/"+(pick.formula||pick.op);
   const child={id,path:live.path.concat(pick.op),matrix,train,source:pick.source||"rule"};
   nodes.push(child);children.push(child);
   const gain=train.score-live.train.score;
   feedback.push({op:pick.op,gain,tag:pick.ast?Object.keys(verbs62).indexOf(pick.op):11+actions6.indexOf(pick.op)});
   yield {stage:"修改与训练",gen,id,train,gain}
  }
  live=children.sort((a,b)=>b.train.score-a.train.score)[0];
  rounds.push({gen,issue,memory,slate,advance:live.id,receipt,fail});
  yield {stage:"代际反馈",gen,advance:live.id}
 }
 // Fix one challenger on training information alone. No runner-up substitution after review.
 const best=nodes.slice(1).sort((a,b)=>b.train.score-a.train.score)[0];
 const audit=n=>simulate6(p,env,n.matrix,c,"review").summary;
 const control=audit(parent),challenger=audit(best);
 const reasons=[];
 if(best.train.empty||challenger.empty)reasons.push("存在空信号");
 if(best.train.score<=parent.train.score)reasons.push("训练目标未改善");
 if(challenger.net<=control.net)reasons.push("审核净收益未超过父本");
 if(challenger.dd>control.dd*1.2)reasons.push("审核回撤超过父本的 1.2 倍");
 if(challenger.risk>control.risk+.15)reasons.push("审核风格增量超过 0.15");
 const accepted=!reasons.length,choice=accepted?best:parent;
 yield {stage:"审核锁定",choice:choice.id,control,challenger,reasons};
 const baseline=simulate6(p,env,root,c,"test"),test=simulate6(p,env,best.matrix,c,"test");
 const result={version:D.meta.version,code:D.meta.code,data:p.unit==="basket"?D.meta.baskets:D.meta.privatePanel,
  unit:p.unit,agent:online?"flash":"rule",config:{...c},rounds,nodes:nodes.map(({id,train,source})=>({id,train,source})),control,challenger,
  reasons,choice:choice.id,best:best.id,accepted,baseline,test,delta:accepted?test.summary.net-baseline.summary.net:0};
 yield {stage:"留出验证",result};
 return result
}
function run6(p,c){
 let last;
 for(const step of research6(p,c))last=step;
 return last.result
}
