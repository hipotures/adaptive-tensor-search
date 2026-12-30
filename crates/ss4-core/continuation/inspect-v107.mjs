import fs from 'node:fs'
import assert from 'node:assert/strict'
const get=x=>JSON.parse(fs.readFileSync(x))
const summary=get('results/summary.json'),deep=get('results/deep.json').data.checks
const p=summary.parents
const sum=f=>p.reduce((s,x)=>s+f(x),0)
const totals=Object.fromEntries(Object.keys(p[0].stats).map(k=>[k,sum(x=>x.stats[k])]))
for(const k of ['cuts','before','pending'])totals[k]=sum(x=>x[k])
if(!summary.fixture)assert.equal(totals.cuts+totals.deferred+totals.pending,147456)
const rows=[],stops=[],bands=[],tries=[0,0,0],success=[0,0,0],satTimes=[]
const inc=(m,k)=>m[k]=(m[k]||0)+1
let prev=0
for(const max of [8192,16384,32768,65536]){
 const set=deep.filter(r=>r.nodes>prev&&r.nodes<=max)
 bands.push({from:prev+1,to:max,cuts:set.filter(r=>r.reason==='quotient').length,models:set.filter(r=>r.model).length})
 prev=max
}
for(const parent of p){
 const name=parent.name,dir='results/'+name+'/',before=get('seed/'+name+'/map.json'),after=get(dir+'map.json')
 const reasons={},a={},masks={},skipped={},source={},later={}
 let satMS=0
 for(const file of fs.readdirSync(dir).filter(v=>v.startsWith('prefix-'))){
   const {id,attempts,capacity,prefix_model}=get(dir+file).data
   const as=attempts.map((t,i)=>{
     tries[i]++
     const models=t.models.length
     const sat=t.sat
     for(const z of sat){satMS+=z.ms;satTimes.push(z.ms)}
     const left=t.outstanding.length-sat.filter(z=>z.native==='unsat'&&z.chain==='unsat').length
     const closed=!models&&!left
     if(closed)success[i]++
     return {mask:t.stage[1],models,left,sat:sat.length,closed}
   })
   const solved=as.findIndex(x=>x.closed)
   assert.equal(!!capacity||solved>=0,after[id]===6)
   if(before[id]===8)inc(source,capacity?'capacity':solved)
   if(as.length>1){
     inc(later,capacity?'capacity':solved)
     if(solved>0)inc(masks,as[solved].mask)
   }
   if(!capacity&&solved<0){
     const reason=prefix_model?'Verified prefix model':as.some(x=>x.sat)?'SAT unknown':as.every(x=>x.models)?'Models in all directions':'No decision'
     inc(reasons,reason);inc(a,id%32)
     inc(skipped,as.map(x=>x.mask).join(','))
     stops.push({name,id,A:id%32,B:id>>5,reason,attempts:as,file:dir+file})
   }
 }
 rows.push({name,reasons,a,skipped,masks,source,later,satMS})
}
satTimes.sort((a,b)=>a-b)
const stats={totals,bands,tries,success,rows,satMS:[satTimes[0],satTimes[Math.floor(satTimes.length/2)],satTimes.at(-1),satTimes.reduce((a,b)=>a+b,0)]}
assert.equal(stops.length,totals.deferred)
fs.writeFileSync('frontier-v107.json',JSON.stringify({stats,stops},null,2))
console.log(JSON.stringify(stats))
