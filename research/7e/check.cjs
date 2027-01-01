const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
function start(file,nodes,ctx={}){
 ctx.document={getElementById(k){return nodes[k]??={value:""}}}
 vm.runInNewContext(fs.readFileSync(__dirname+'/'+file+'.html','utf8').match(/<script>([\s\S]*?)<\/script>/)[1],ctx)
 return ctx
}
const n={arm:{value:'A'},mode:{value:'stress'},kind:{value:'fixed'}}
start("index",n)
let count=0,p=0
for(const arm of ['A','D','H'])for(const y of [2013,2014,2015,2016,2021,2025,2026]){
 n.arm.value=arm;n.year.value=String(y);n.year.onchange()
 for(const m of ["normal","stress"])for(const k of ["main","fixed","cash","fast","full"]){
  n.mode.value=m;n.kind.value=k;n.kind.onchange()
  assert(n.table.innerHTML.includes('动态等权'))
  assert(!/NaN|undefined/.test(n.chart.innerHTML+n.table.innerHTML+n.cards.innerHTML+n.extra.textContent));count++
 }
 for(let i=0;i<(y===2026?2:1);i++)for(let r=0;r<5;r++)for(let j=0;j<36;j++){
  n.origin.value=i;n.rep.value=r;n.parent.value=j;n.parent.onchange()
  assert(!/NaN|undefined/.test(n.trace.innerHTML));assert.equal(n.trace.innerHTML.split('<article>').length,7);p++
 }
}
console.log(count,'scenarios,',p,'factor traces')
