// Run the site's rendering and routing functions with Node's standard library.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const page=fs.readFileSync("index.html","utf8");
const parts=[...page.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)];
assert.equal(parts.length,2);
const elements={dataset:{textContent:parts[0][1]}};
const context={URLSearchParams,location:{hash:""},window:{addEventListener(){}},
 document:{getElementById:id=>elements[id]??={},addEventListener(){}},assert,console};
const checks=()=>{
 function show(hash){
   location.hash=hash;render();
   assert(!/undefined|NaN|Infinity/.test($("view").innerHTML),hash);
   return record();
 }
 for(let i=1;i<=tour.length;i++)show("#tour="+i);
 for(const c of D.chains) for(const step of c.steps){
   const f=show(link({p:c.period,a:c.arm,g:step.generation,v:"line"}));
   assert.equal(f.decision.steps[f.config.generation-1].child,step.child)
 }
 for(const q of D.decisions){
   const f=show(link({v:"search",m:q.mode,s:q.policy,t:q.t,r:q.rep}));
   assert.equal(f.decision.selected,q.selected);
 }
 for(const x of D.summary) for(const [fee,k] of [["0","gross"],["5","net"],["10","stress"],["15","stress15"]]){
   const f=show(link({v:"pnl",m:x.mode,s:x.policy,pool:x.sample,w:x.w,fee}));
   assert(Math.abs(sum(f.results)-Number(x[k]))<1e-5)
 }
 show("#v=about");show("#v=memory");assert.equal(filtered.length,496);
 filterMemory("CN02");assert(filtered.length>0&&filtered.length<496);
 show("#v=%3Cscript%3E&g=999&r=6");assert.equal(state.v,'task' );
 console.log("PASS 7 tour steps, 286 edits, 624 decisions, 672 fee scenarios, memory search");
};
vm.runInNewContext(parts[1][1]+"\n("+checks.toString()+")()",context,{timeout:30000});
