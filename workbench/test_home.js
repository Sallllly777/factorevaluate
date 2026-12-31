/* Exercise all four pair questions and fee levels against the independent audit. */
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("index.html","utf8");
const scripts=[...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)];
const el={dataset:{textContent:scripts[0][1]}};
const exercise=()=>{
 const near=(v,n)=>assert(Math.abs(v-n)<0.005001);
 assert.equal(state.v,"overview");
 assert.equal(state.pair,"LM-RM");
 assert($("view").innerHTML.includes("30.51"));
 let csv;
 download=(_,body)=>csv=body;
 for(const pair of Object.keys(pairs6e))for(const fee of [0,5,10,15]){
   location.hash="#v=overview&pair="+pair+"&fee="+fee;
   render();
   const [a,b]=pair.split("-");
   assert(!/undefined|NaN|Infinity/.test($("view").innerHTML));
   for(const k of [a,b])near(curve6e(k,fee).net,D.review6e[k].stress[fee/5]);
   $("date6e").oninput({target:{value:81}});
   $("csv6e").onclick();
   const lines=csv.trim().split("\n");
   assert.equal(lines.length,83);
   const end=lines.at(-1).split(",");
   assert.equal(end[1],"2025-12-31");
   near(+end[5],D.review6e[a].stress[fee/5]);
   if(fee===5)near(+end[7],D.review6e[pair].diff);
 }
 for(const seed of Object.keys(D.study62.cases))for(const arm of Object.keys(arms)){
   location.hash=caseURL(seed,arm);
   render();
   assert.equal(state.v,"cases");assert.equal(caseSeed62,seed);assert.equal(arm62,arm);
   assert(!/undefined|NaN|Infinity/.test($("view").innerHTML))
 }
 location.hash="#v=overview&pair=bad&fee=invalid";
 render();assert.equal(state.pair,"LM-RM");assert.equal(state.fee,"5");
 console.log("PASS overview, 16 paired fee scenarios and CSV exports, 144 case routes");
};
vm.runInNewContext(scripts[1][1]+"\n("+exercise.toString()+")()",{
 document:{getElementById:k=>el[k]??={},addEventListener(){}},window:{addEventListener(){}},
 location:{hash:""},URLSearchParams,assert,console
},{timeout:30000});
