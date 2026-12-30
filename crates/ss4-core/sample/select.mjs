import fs from 'node:fs'
import assert from 'node:assert/strict'
const input=JSON.parse(fs.readFileSync('plans.json'))
const groups=new Map()
for(const x of input){
 if(x.goal!==18||x.arm!==1||x.orbit==='0123467'&&x.index===3266)continue
 assert.equal(x.visited,256)
 assert.equal(x.covers,0)
 assert.equal(x.nominal,16384)
 if(!groups.has(x.orbit))groups.set(x.orbit,[])
 groups.get(x.orbit).push({orbit:x.orbit,pivot:x.index,open:256-x.excluded,stages:x.stages})
}
const sample=[]
assert.equal(groups.size,3)
for(const [orbit,parents] of [...groups].sort()){
 assert.ok(parents.length>=3&&parents.length%2===1)
 parents.sort((a,b)=>a.open-b.open||a.pivot-b.pivot)
 for(const [band,p] of [['low',parents[0]],['median',parents[(parents.length-1)/2]],['high',parents.at(-1)]]){
   sample.push({...p,band})
 }
}
fs.writeFileSync('sample.json',JSON.stringify(sample,null,2))
