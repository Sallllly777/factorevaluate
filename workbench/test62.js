const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const scripts=[...fs.readFileSync("index.html","utf8").matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)];
const elements={dataset:{textContent:scripts[0][1]}};
const check=()=>{
 assert(!taskView().includes('type="password"'));
 for(const s of ["x","add(x,x)","smooth(x,99)","reverse(alert(x))","eval(x)","neutral(x);","abs(abs(abs(abs(x))))","reverse(r)","smooth(innovation(x),5)"])assert.throws(()=>parse62(s));
 assert.equal(parse62("mix(attenuate(x),r,30)").ast[0],"mix");
 const book=D.study62.cases;
 assert.equal(Object.keys(book).length,36);
 for(const arm of ["R","RM","L","LM"]){
   const list=Object.values(book).map(a=>a[arm]);
   let slots=0, hits=0, fees=0;
   for(const r of list){
    arm62=arm;caseSeed62=r.config.seed;
    const html=caseView62();
    assert(!/undefined|NaN|Infinity|type="password"/.test(html));
    assert(html.includes(r.config.seed));
    for(const g of r.rounds){
      slots+=g.slate.length;
      if(g.receipt){
        const x=clean62(g.receipt);fees+=x.cost;
        assert.equal(JSON.stringify(x.ideas,Object.keys(x.ideas).sort()),JSON.stringify(g.receipt.ideas));
        for(const a of g.slate)if(a.ast){hits++;assert.equal(parse62(x.ideas[a.slot]).formula,a.formula)}
      }
    }
   }
   const score=D.study62.results[arm];
   assert.equal(slots,216);
   assert.equal(hits,arm[0]==="L"?216-score.fallback:0);
   assert(Math.abs(fees-score.cost)<1e-8);
   for(const [i,row] of score.days.entries()){
     assert(Math.abs(row.net-avg(list,r=>r[r.accepted?"test":"baseline"].days[i].net))<1e-6);
     assert(Math.abs(row.net-row.gross+5*row.traded)<1e-6)
   }
   assert(Math.abs(statistics(score.days).dd-score.dd)<1e-6)
 }
 const p=D.baskets, c={...selection6,seed:"CN03",memory:true};
 function submit(){
   const it=research6(p,c,true),arr=[];
   let x=it.next(),r;
   while(!x.done){
    const e=x.value;
    if(e.result)r=e.result;
    if(e.packet){
      arr.push(e.packet);
      assert(!/CN03|2024-|2025-|stock|symbol|formula/.test(JSON.stringify(e.packet)));
    }
    x=it.next(e.packet?book.CN03.LM.rounds[e.gen-1].receipt:undefined);
   }
   return JSON.stringify([arr,r.choice,r.nodes,r.control,r.challenger])
 }
 const before=submit();
 p.bp.slice(windows6.test[0]).forEach(row=>row.fill(1000));
 assert.equal(submit(),before);
 console.log("PASS 144 stock paths, 216 receipts, 4 daily curves, parser, blind holdout, offline mode");
};
vm.runInNewContext(scripts[1][1]+"\n("+check.toString()+")()",{document:{getElementById:id=>elements[id]??={},addEventListener(){}},window:{addEventListener(){}},location:{hash:""},URLSearchParams,assert,console});
