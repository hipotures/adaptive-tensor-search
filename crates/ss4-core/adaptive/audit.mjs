import fs from 'node:fs'
import crypto from 'node:crypto'
import assert from 'node:assert/strict'
const get=n=>JSON.parse(fs.readFileSync('results/'+n+'.json','utf8'))
const unpack=n=>{
 const {sha,data}=get(n)
 assert.equal(crypto.createHash('sha256').update(JSON.stringify(data)).digest('hex'),sha)
 return data
}
const s=get('summary'),map=get('map'),cal=unpack('policy')
const fixture=process.argv.includes('--fixture')
assert.equal(fixture,s.fixture)
assert.equal(s.status,'completed')
assert.deepEqual(cal,s.calibration)
assert.equal(cal.limit,cal.prefixes>0&&cal.late_decisions*cal.b_ns>cal.extra_ns*cal.prefixes?16384:4096)
const codes={flattening:1,h:1,koszul:2,centroid:3,quotient:4,model:5,nodes:7,dims:7,gap:7}
const rows=Array.from({length:4},()=>new Map()),owners=rows.map(()=>new Map()),children=new Map(),orig=new Map()
const branchId=new Set()
function verify(r,goal){
 const [a,b,c]=r.tensor.dims
 const x=Array(a*b).fill(0)
 assert(r.model.length<=goal)
 for(const [u,v,w] of r.model){
 assert(u>0&&u<2**a&&v>0&&v<2**b&&w>0&&w<2**c)
 for(let i=0;i<a;i++)for(let j=0;j<b;j++)if((u>>i)&(v>>j)&1)x[i*b+j]^=w
 }
 assert.deepEqual(x,r.tensor.bits)
}
for(let n=0;n<s.batches;n++){
 const {spec,new:jobs}=unpack('chunk-'+String(n).padStart(6,'0'))
 const p=spec.phase
 assert.equal(spec.limit,[16384,4096,cal.limit,4096][p])
 assert.equal(spec.goal,18-p%2)
 for(const r of jobs){
 assert(!owners[p].has(r.id));owners[p].set(r.id,r)
 assert.equal(r.id,r.owner);assert(r.nodes<=spec.limit);assert(codes[r.reason])
 assert.equal(r.reason==='model',!!r.model)
 if(r.model)verify(r,spec.goal)
 }
 let cuts=0,models=0
 for(const [offset,[i,x]] of spec.keys.entries()){
 assert(!rows[p].has(i))
 const ref=x>=2**30?owners[p-2].get(x-2**30):owners[p].get(x)
 assert(ref);assert(codes[ref.reason])
 rows[p].set(i,{code:codes[ref.reason],owner:x,axis:p===2?spec.meta.axis[offset]:undefined})
 if(codes[ref.reason]<=4)cuts++
 if(codes[ref.reason]===5)models++
 }
 if(p%2){
 const {parent,stages}=spec.meta
 assert.equal(rows[p-1].get(parent).code,7)
 assert(!branchId.has(p+':'+parent));branchId.add(p+':'+parent)
 assert.equal(stages.length,1)
 const count=2**stages[0][2]
 assert(count<=256)
 assert.equal(spec.keys.length,count)
 for(let j=0;j<count;j++)assert.equal(spec.keys[j][0],parent*256+j)
 if(p===3){
 assert.equal(stages[0][0],spec.meta.axis)
 assert.equal(spec.meta.axis,rows[2].get(parent).axis)
 children.set(parent,{cuts,models,count,state:cuts===count?6:models>0?9:8})
 }
 }
}
assert.equal(rows[0].size,fixture?4:951)
assert.equal(rows[2].size,fixture?32:16384)
const expected=Array(16384).fill(0)
for(const [i,{code,owner,axis}] of rows[2]){
 assert(i>=0&&i<rows[2].size)
 expected[i]=code
 if(code===7){
 const key=owner+"/"+axis
 const j=orig.get(key)??i
 orig.set(key,j)
 assert(children.has(j))
 expected[i]=children.get(j).state
 }
}
assert.equal(children.size,orig.size)
assert.deepEqual(expected,map)
assert.equal(s.processed??s.finished,rows[2].size)
assert.equal(s.excluded,expected.filter(x=>x>0&&(x<=4||x===6)).length)
assert.equal(s.closed,!fixture&&s.excluded===16384)
for(let i=0;i<4;i++){
 assert.equal(rows[i].size,s.stats[i].images);assert.equal(owners[i].size,s.stats[i].unique)
 assert.equal(s.stats[i].aliases,rows[i].size-owners[i].size)
}
console.log(JSON.stringify({batches:s.batches,cal,ab:s.stats[2].reasons,b:s.stats[3].reasons,closed:s.closed,excluded:s.excluded,finished:s.finished,remaining:map.flatMap((x,i)=>[5,7,8,9].includes(x)?[i]:[])}))
