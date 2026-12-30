import fs from 'node:fs'
import crypto from 'node:crypto'
import assert from 'node:assert/strict'
const get=file=>JSON.parse(fs.readFileSync(file,'utf8'))
const summary=get('results/summary.json'),sample=get('sample.json')
const fixture=process.argv.includes('--fixture')
assert.equal(summary.fixture,fixture)
assert.deepEqual(summary.parents.map(p=>p.case),sample)
assert.equal(sample.length,9)
assert.equal(new Set(summary.parents.map(p=>p.name)).size,9)
const codes={flattening:1,h:1,koszul:2,centroid:3,quotient:4,model:5,nodes:7,dims:7,gap:7,light:7}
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
const reports=[]
for(const p of summary.parents){
 const base='results/'+p.name+'/'
 const owners=[new Map(),new Map()],seen=[new Set(),new Set()]
 const expected=Array(16384).fill(0),queue=[],first=new Map()
 const counts=[{},{}],frontier=[]
 let halt='',sub=0,aliases=0
 function propagate(){
   while(queue.length&&queue[0].id!==queue[0].first&&expected[queue[0].first]===6){
     const x=queue.shift()
     expected[x.id]=6;aliases++
   }
 }
 for(let n=0;n<p.batches;n++){
   assert(!halt)
   const {data,sha}=get(base+'chunk-'+String(n).padStart(6,'0')+'.json')
   assert.equal(crypto.createHash('sha256').update(JSON.stringify(data)).digest('hex'),sha)
   const {spec,new:jobs}=data, {phase,goal,limit,keys,meta}=spec
   assert.equal(meta.case,p.name)
   assert([0,1].includes(phase))
   assert.equal(goal,18-phase)
   assert.equal(limit,phase?4096:16384)
   if(phase){
     propagate()
     const x=queue.shift()
     assert.equal(x.id,x.first)
     assert.equal(x.id,meta.parent)
     assert.equal(x.axis,meta.axis)
     assert.equal(expected[x.id],7)
     assert.equal(meta.stages.length,1)
     assert.equal(meta.stages[0][0],meta.axis)
     assert.equal(keys.length,2**meta.stages[0][2])
     assert(keys.length<=256)
     assert.equal(seen[0].size,fixture?32:16384)
     sub++
   }else{
     assert(!sub)
     assert.equal(keys.length,fixture?32:256)
   }
   for(const r of jobs){
      assert(!owners[phase].has(r.id))
      assert.equal(r.id,r.owner)
      assert(r.nodes<=limit && codes[r.reason])
      assert.equal(!!r.model,r.reason==='model')
      if(r.model)verify(r,goal)
      owners[phase].set(r.id,r)
   }
   const states=[]
   for(const [j,[id,owner]] of keys.entries()){
      assert(!seen[phase].has(id))
      if(phase)assert.equal(id,meta.parent*256+j)
      else if(!fixture){
        const i=seen[0].size
        assert.equal(id,p.case.stages[0][0]===0?i:Math.floor(i/512)+32*(i%512))
      }
      seen[phase].add(id)
      assert(seen[phase].has(owner))
      const r=owners[phase].get(owner)
      assert(r)
      const state=codes[r.reason]
      counts[phase][r.reason]=(counts[phase][r.reason]??0)+1
      states.push(state)
      if(!phase){
        assert.equal(expected[id],0)
        expected[id]=state
        if(state===7){
           const axis=meta.axis[j],key=owner+'/'+axis
           if(!first.has(key))first.set(key,id)
           queue.push({id,first:first.get(key),axis})
        }
      }
      if(state===5||phase&&state===7){
        assert(r.tensor)
        frontier.push({chunk:n,ab:phase?meta.parent:id,leaf:phase?j:null,reason:r.reason,owner})
      }
   }
   if(!phase && states.includes(5))halt='AB model'
   if(phase){
     expected[meta.parent]=states.includes(5)?9:states.includes(7)?8:6
     if(states.includes(5))halt='B model'
     else if(states.includes(7))halt='B limit'
   }
 }
 while(aliases<p.aliases){
    const x=queue.shift()
    assert(x.id!==x.first&&expected[x.first]===6)
    expected[x.id]=6;aliases++
 }
 assert.equal(aliases,p.aliases)
 assert.equal(sub,p.branches)
 assert.deepEqual(get(base+'map.json'),expected)
 for(const phase of [0,1]){
   const st=p.stats[phase]
   assert.equal(seen[phase].size,st.images)
   assert.equal(owners[phase].size,st.unique)
   assert.equal(st.images-st.unique,st.aliases)
   assert.deepEqual(counts[phase],st.reasons)
 }
 assert.equal(p.ab,seen[0].size)
 assert.equal(p.b,seen[1].size)
 assert.equal(p.cuts,expected.filter(x=>x>0&&(x<=4||x===6)).length)
 assert.equal(p.phase==='Closed',p.cuts===16384&&!fixture)
 if(halt)assert.equal(p.phase,halt)
 else assert(['Closed','AB','B','Fixture'].includes(p.phase))
 if(!fixture)assert.notEqual(p.phase,'Fixture')
 reports.push({name:p.name,phase:p.phase,ab:p.ab,b:p.b,cuts:p.cuts,frontier})
}
console.log(JSON.stringify(reports))
