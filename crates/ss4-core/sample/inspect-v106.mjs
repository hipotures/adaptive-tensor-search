import fs from 'node:fs'
import assert from 'node:assert/strict'
const get=x=>JSON.parse(fs.readFileSync(x))
const summary=get('results/summary.json'),cases=summary.parents
const sum=(f,ps=cases)=>ps.reduce((s,p)=>s+f(p),0)
const totals=ps=>({ab:sum(p=>p.ab,ps),direct:sum(p=>p.stats[0].cuts,ps),needB:sum(p=>p.stats[0].open,ps),attempted:sum(p=>p.branches,ps),closedB:sum(p=>p.counts[6],ps),pending:sum(p=>p.counts[7],ps),blocked:sum(p=>p.counts[8],ps),cuts:sum(p=>p.cuts,ps),visits:sum(p=>p.b,ps),leafLimits:sum(p=>p.stats[1].open,ps),ms:sum(p=>p.ms,ps)})
const stages=[0,1].map(i=>Object.fromEntries(['images','unique','aliases','cuts','open','models','h','quotient','late'].map(k=>[k,sum(p=>{const s=p.stats[i];return k==='late'?s.dfs_cuts[1]+s.dfs_cuts[2]:s[k]??s.reasons[k]??0})])))
const groups=key=>Object.fromEntries([...new Set(cases.map(p=>p.case[key]))].map(g=>[g,totals(cases.filter(p=>p.case[key]===g))]))
function rank(vs){
 const pivots=[]
 for(let x of vs)while(x){
  const k=31-Math.clz32(x)
  if(pivots[k])x^=pivots[k]
  else{pivots[k]=x;break}
 }
 return pivots.filter(Boolean).length
}
function parity(x){x^=x>>>16;x^=x>>>8;x^=x>>>4;return 0x6996>>>(x&15)&1}
const frontier=[]
for(const p of get('results/audit.json')){
 const hist={}
 for(const f of p.frontier){
  const path='results/'+p.name+'/chunk-'+String(f.chunk).padStart(6,'0')+'.json'
  const {spec,new:jobs}=get(path).data
  const r=jobs.find(x=>x.id===f.owner)
  assert.equal(r.nodes,4096);assert.equal(r.reason,'nodes')
  assert.equal(spec.meta.parent,f.ab);assert.equal(f.leaf+256*f.ab,f.owner)
  const {dims,bits}=r.tensor
  const [a,b,c]=dims
  assert.equal(rank(bits),c);assert.equal(a*b,bits.length);assert(c<=16)
  const low=[]
  for(let m=1;m<2**c;m++){
    const rows=[]
    for(let i=0;i<a;i++){
      let row=0
      for(let j=0;j<b;j++)row|=parity(m&bits[i*b+j])<<j
      rows.push(row)
    }
    if(rank(rows)<=2)low.push(m)
  }
  const h=rank(low)
  assert(h>=r.h && h+2**(17-c)-1>=17)
  frontier.push({parent:p.name,...f,stage:spec.meta.stages[0],h,low:low.length,tensor:r.tensor,path})
  const k=dims.join('x')+' h='+h
  hist[k]=(hist[k]??0)+1
 }
 console.log(p.name,hist)
}
const report={totals:totals(cases),byOrbit:groups('orbit'),byBand:groups('band'),stages,distinct:new Set(frontier.map(x=>JSON.stringify(x.tensor))).size}
fs.writeFileSync('frontier-v106.json',JSON.stringify({report,frontier},null,2))
console.log(report.totals,stages,report.distinct)
