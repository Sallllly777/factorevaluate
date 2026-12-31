// Standard library runner for 6C/6D. Reads the same code and data as the browser.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const page=fs.readFileSync("index.html","utf8");
const scripts=[...page.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)];
const el={dataset:{textContent:scripts[0][1]}};
const priv=process.argv.includes("--private");
const raw=priv?fs.readFileSync(".local/workbench6/private-stock.json"):null;
const context={document:{getElementById:key=>el[key]??={},addEventListener(){}},console,assert,
  window:{addEventListener(){}},URLSearchParams,location:{hash:""},full:process.argv.includes("--all"),
  stocks:raw?JSON.parse(raw):null};
if(process.argv.includes("--all"))fs.mkdirSync("runs",{recursive:true});
const execute=()=>{
 const panel=stocks||D.baskets;
 const near=(x,y)=>assert(Math.abs(+x- +y)<1e-5,JSON.stringify([x,y]));
 if(!stocks){
  location.hash="#v=audit";render();assert($("detail").innerHTML.includes("2026-07-15"));
  for(const row of D.summary){
   const report=account({pool:row.sample,w:row.w,m:row.mode,s:row.policy,draw:"mean",fee:5});
   for(const k of ["net","gross","fees","dd","delta"])near(report.risk[k],row[k]);
   near(total(report.parts),row.delta);
   near(total(report.days,d=>d.grossDelta+d.saved),row.delta);
   near(total(report.annual,a=>a[1].net),row.net)
  }
  const a=account({...state,draw:"0"});
  assert.equal(num(a.risk.net),"2315.98");
  const changed={...panel,bp:panel.bp.map((v,i)=>i<207?v:v.map(k=>-k))};
  const first=run6(panel,selection6),second=run6(changed,selection6);
  assert.equal(first.choice,second.choice);assert.deepEqual(first.rounds,second.rounds);
  assert.deepEqual(first.challenger,second.challenger);
  assert.notEqual(first.baseline.summary.net,second.baseline.summary.net);
  assert.throws(()=>run6(panel,{...selection6,fee:-1}));
  assert.throws(()=>run6(panel,{...selection6,seed:"bad"}));
  const block=execute6([0,.3,-.2],[.5,0,-.4],[2,1,1]);
  assert.deepEqual(block.held,[0,.3,-.2]);
  const candidate=run6(panel,{...selection6,goal:"cost",fee:10,depth:1,hold:10});
  assert.equal(candidate.nodes.length,3);
  location.hash="";render();
  console.log("PASS 168 attributions, holdout perturbation, execution blocks, routing")
 }
 const results=[];
 for(const seed of (full?panel.factors:["CN02","CN06"]))for(const memory of [true,false]){
  assert(D.formulas[seed]);
  const config={...selection6,seed,memory};
  const a=run6(panel,config);
  assert.equal(a.nodes.length,7);
  assert.equal(a.control.n,55);assert.equal(a.baseline.days.length,82);
  assert(a.nodes.every(q=>q.train.end<a.control.start));
  assert(a.control.end<a.baseline.summary.start);
  assert.equal(a.rounds.some(q=>q.memory.length>0)&&!memory,false);
  for(const q of a.rounds)for(const y of q.memory)assert(y.p.startsWith("24"));
  for(const trial of [a.baseline,a.test]){
   near(total(trial.days,d=>d.gross-d.traded*config.fee),trial.summary.net);
   for(const d of trial.days)assert(d.signal<d.entry&&d.entry<d.valuation)
  }
  near(a.delta,a.accepted?a.test.summary.net-a.baseline.summary.net:0);
  const brief={seed,memory,unit:a.unit,choice:a.choice,best:a.best,accepted:a.accepted,
   path:a.nodes.map(q=>q.id),delta:a.delta,base:a.baseline.summary.net,test:a.test.summary.net,
   blocked:a.test.summary.blocked,reasons:a.reasons,version:a.version,code:a.code};
  results.push(brief);
  if(!full)console.log(seed,memory,a.choice,brief.base,brief.test,brief.delta)
 }
 if(full)emit(results);
 for(const memory of [true,false]){
  const g=results.filter(r=>r.memory===memory);
  console.log(panel.unit,memory,g.length,"adopted",g.filter(r=>r.accepted).length,
   "wins",g.filter(r=>r.delta>0).length,"mean delta",avg(g,r=>r.delta))
 }
};
context.emit=results=>{
 const saved=fs.readFileSync("reports/research6/paired.csv","utf8").trim().split(/\r?\n/).slice(1)
   .map(line=>line.split(",")).filter(v=>v[0]===results[0].unit);
 assert.equal(saved.length,36);
 for(const row of saved){
  const pair=results.filter(v=>v.seed===row[1]);
  assert.equal(pair.length,2);
  assert.equal(pair[0].choice,row[6]);
  assert.equal(pair[1].choice,row[7]);
  assert(Math.abs(pair[0].delta-Number(row[9]))<1e-5);
  assert(Math.abs(pair[1].delta-Number(row[10]))<1e-5);
 }
 fs.writeFileSync("runs/6d-"+results[0].unit+".json",JSON.stringify(results,null,2))
};
vm.runInNewContext("const {Math,Number,Array}=standard;\n"+scripts[1][1]+"\n("+execute.toString()+")()",
  {...context,standard:{Math,Number,Array}},{timeout:600000});
