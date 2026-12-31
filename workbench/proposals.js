// Tiny expression language. Parse into typed nodes. No evaluation of source text.
const verbs62={neutral:1,attenuate:1,reverse:1,innovation:1,abs:1,smooth:2,add:2,sub:2,mul:2,mix:3};
const issue62=["exposure","turnover","weak","decay","drawdown","healthy"];
const leaves62=["x","r","s","b","v","l"];
function parse62(input){
 if(typeof input!=="string"||input.length>120)throw Error("长度");
 const formula=input.toLowerCase().replace(/\s/g,"");
 const tokens=formula.match(/[a-z]+|[0-9]+|[(),]/g)||[];
 if(tokens.join("")!==formula)throw Error("字符");
 let pos=0,count=0,lookback=0;
 function take(t){if(tokens[pos++]!==t)throw Error("括号")}
 function node(depth){
  const k=tokens[pos++];
  if(leaves62.includes(k))return k;
  if(!Object.hasOwn(verbs62,k)||depth>3||++count>5)throw Error("算子或深度");
  take("(");
  const a=[];
  for(let i=0;i<verbs62[k];i++){
   if(i)take(",");
   if(k==="smooth"&&i===1||k==="mix"&&i===2){
    const w=Number(tokens[pos++]);
    if(!(k==="smooth"?[3,5,10,15]:[20,30,40,50,60,70,80]).includes(w))throw Error("权重或窗口");
    if(k==="smooth")lookback+=w-1;
    a.push(w);
   }else a.push(node(depth+1))
  }
  if(k==="innovation")lookback+=14;
  if(["add","sub","mix","mul"].includes(k)&&JSON.stringify(a[0])===JSON.stringify(a[1]))throw Error("同源分支");
  take(")");
  return [k,...a]
 }
 const ast=node(1);
 if(!count||!tokens.includes("x")||tokens.length!==pos||lookback>14)throw Error("结构或预热期");
 return {ast,formula}
}
function eval62(ast,x,env){
 if(typeof ast==="string"){
  if(ast==="x")return x;
  if(ast==="r")return env.rev;
  return env.risk[leaves62.indexOf(ast)-2].map(row=>rank6(row))
 }
 const [op,a,b,z]=ast,A=eval62(a,x,env);
 if(["neutral","attenuate","reverse","innovation"].includes(op))return edit6(A,op,env);
 if(op==="smooth")return A.map((row,t)=>rank6(row.map((v,i)=>{
  if(t<b-1||!Number.isFinite(v))return NaN;
  let sum=0,n=0;
  for(let j=0;j<b;j++){const y=A[t-j][i];if(Number.isFinite(y)){sum+=y*(b-j);n+=b-j}}
  return n?sum/n:NaN
 })));
 if(op==="abs")return A.map(row=>rank6(row.map(Math.abs)));
 const B=eval62(b,x,env);
 return A.map((row,t)=>rank6(row.map((v,i)=>{
  const y=B[t][i];
  return op==="add"?v+y:op==="sub"?v-y:op==="mul"?v*y:(z*v+(100-z)*y)/100
 })))
}
function packet62(c,gen,issue,live,mem,feedback){
 const a=live.train,round=x=>Math.round(1000*x)/1000;
 return {g:gen,defect:issue62.indexOf(issue),goal:["net","risk","cost"].indexOf(c.goal),hold:c.hold,fee:c.fee,
  train:[a.net/a.n,a.tail,a.dd,a.risk,a.turn,a.score].map(round),
  history:mem.map(r=>[actions6.indexOf(r.op),round(r.repair),round(r.risk),round(r.turn),r.match]),
  prior:feedback.slice(-4).map(r=>[r.tag,round(r.gain)])}
}
function slate62(reply,rule){
 const out=[],fail=[];
 for(const k of ["a","b"]){
  try{
   const f=parse62(reply?.[k]);
   if(out.some(o=>o.formula===f.formula))throw Error("重复");
   const aim=reply[k+"Aim"];
   out.push({...f,source:"model",op:f.ast[0],slot:k,aim:Number.isInteger(aim)&&aim>=0&&aim<=5?aim:null})
  }catch(e){fail.push(k+" · "+e.message)}
 }
 const aliases={neutral:"neutral(x)",attenuate:"attenuate(x)",reverse:"reverse(x)",decay5:"smooth(x,5)",decay15:"smooth(x,15)",innovation:"innovation(x)",contrarian:"mix(x,r,70)"};
 for(const item of rule){
  if(out.length>=2)break;
  if(!out.some(o=>o.formula===aliases[item.op]))out.push({...item,source:"fallback"})
 }
 return {out,fail}
}
function explain62(a){
 if(typeof a!=="object")return ({x:"当前父代",r:"五日反转",s:"规模",b:"贝塔",v:"波动",l:"流动性"})[a]??String(a);
 const names={neutral:"中性化",attenuate:"半中性化",innovation:"偏离均值",smooth:"线性平滑",reverse:"反向",abs:"绝对值",add:"相加",sub:"相减",mul:"交互",mix:"加权混合"};
 return names[a[0]]+"（"+a.slice(1).map(explain62).join("，")+"）"
}
async function* drive62(panel,c,ask){
 const iter=research6(panel,c,!!ask);
 let step=iter.next();
 while(!step.done){
  const e=step.value;
  yield e;
  step=iter.next(e.packet?await ask(e.packet):undefined)
 }
}
