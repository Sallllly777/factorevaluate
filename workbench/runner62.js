const fs=require("node:fs"), vm=require("node:vm"), crypto=require("node:crypto");
const page=fs.readFileSync("index.html","utf8"), D=JSON.parse(page.match(/<script[^>]*>([\s\S]*?)<\/script>/)[1]);
const raw=fs.readFileSync(".local/workbench6/private-stock.json");
if(crypto.createHash("sha256").update(raw).digest("hex")!==D.meta.privatePanel)throw Error("stock mismatch");
const panel=JSON.parse(raw);
const mode=process.argv[2],folder=".local/workbench62/"+mode;
if(!["rules","mock","flash","replay"].includes(mode)||panel.factors.length!==36)throw Error("mode");
fs.mkdirSync(folder,{recursive:true});
const src="const num=(x,d=2)=>(Math.abs(+x)<1e-9?0:Number(x)).toFixed(d);\n"+["risk","engine","proposals"].map(s=>fs.readFileSync("workbench/"+s+".js","utf8")).join("\n");
const execute=vm.runInThisContext("(async function(D,p,c,ask){"+src+"\nfor await(const e of drive62(p,c,ask))if(e.result)return e.result})");
const waits=new Map(), io=["rules","replay"].includes(mode)?null:require("node:readline").createInterface({input:process.stdin});
if(io){
 io.on("line",s=>{const {id,receipt}=JSON.parse(s); waits.get(id)(receipt); waits.delete(id)});
 io.on("close",()=>{if(waits.size)process.exit(1)})
}
const jobs=Array.from({length:72},(_,i)=>i);
async function worker(){
 while(jobs.length){
  const i=jobs.shift(), index=i>>1, memory=!!(i%2), name=index+"."+Number(memory);
  const c={seed:panel.factors[index],memory,hold:5,fee:5,depth:3,goal:"net"};
  const ask=p=>new Promise(resolve=>{
   const id=name+"."+p.g;waits.set(id,resolve);process.stdout.write(JSON.stringify({id,p})+"\n")
  });
  const archived=p=>D.study62.cases[c.seed][memory?"LM":"L"].rounds[p.g-1].receipt;
  const result=await execute(D,panel,c,io?ask:mode==="replay"?archived:null);
  fs.writeFileSync(folder+"/"+name+".json",JSON.stringify(result));
 }
}
Promise.all(Array.from({length:4},worker)).then(()=>{if(io)io.close()}).catch(e=>{console.error(e);process.exit(1)});
