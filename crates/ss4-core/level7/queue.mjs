// The archive anchors the three level-seven orbit representatives. A frame
// cursor that merely reached a resource limit must remain in this queue.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const hash=x=>createHash('sha256').update(x).digest('hex')
const [checkpoint,adaptive,parallel]=process.argv.slice(2)
const raw=fs.readFileSync(checkpoint+'/results/state.bin')
assert.equal(hash(raw),'4f9957a7e623e7769663bac84012ee083f7d34d21fcfdac428e8cb1d83796f58')
assert.equal(hash(raw.subarray(65)),raw.subarray(0,64).toString())
const study=JSON.parse(raw.subarray(65))
assert.equal(study.n,7)
assert.equal(study.cases.length,3)
const single=fs.readFileSync(adaptive+'/results/summary.json')
assert.equal(hash(single),'ddcb572bad709990029321440a9d9f58b2215826157482733d96fd4ddf92884f')
assert.equal(JSON.parse(single).closed,true)
const sample=fs.readFileSync(parallel+'/results/summary.json')
const parents=JSON.parse(sample).parents
assert.equal(parents.length,9)
const excluded=['0123467-3266']
for(const p of parents){
 assert(p.phase==='Closed' && (p.cuts===16384||p.capacity_parent))
 excluded.push(p.name)
}
assert.equal(new Set(excluded).size,10)
const seen=new Set(),counts={}
const lists=study.cases.map(c=>{
 assert(!c.closed&&c.profile==='4+4+1+0')
 const open=c.pivot.filter(p=>p.frame!==3).map(p=>c.code+'-'+p.p)
 for(const name of open){assert(!seen.has(name));seen.add(name)}
 const todo=open.filter(x=>!excluded.includes(x))
 counts[c.code]={open:open.length,queued:todo.length}
 // Shuffle within each orbit independently of projection outcomes.
 return todo.map(x=>[hash('level7-v1/'+x),x]).sort().map(x=>x[1])
})
assert.equal(seen.size,11078)
assert(excluded.every(x=>seen.has(x)))
const waves=Array.from({length:Math.max(...lists.map(l=>l.length))},(_,i)=>lists.map(l=>l[i]).filter(Boolean))
const out={version:1,checkpoint:hash(raw),adaptive:hash(single),sample:hash(sample),counts,excluded,waves}
fs.writeFileSync('level7.json',JSON.stringify(out))
console.log(counts,waves.slice(0,2))
