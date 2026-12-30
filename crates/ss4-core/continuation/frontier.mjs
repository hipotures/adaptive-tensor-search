import fs from 'node:fs'
import assert from 'node:assert/strict'
const get=x=>JSON.parse(fs.readFileSync(x)),frontier=[]
for(const p of get('seed/audit.json')){
 for(const f of p.frontier){
  const path='seed/'+p.name+'/chunk-'+String(f.chunk).padStart(6,'0')+'.json'
  const {spec,new:jobs}=get(path).data
  const r=jobs.find(x=>x.id===f.owner)
  assert.equal(f.reason,'nodes');assert.equal(r.nodes,4096);assert.equal(r.reason,'nodes')
  assert.equal(spec.meta.parent,f.ab);assert.equal(f.leaf+256*f.ab,f.owner)
  frontier.push({parent:p.name,...f,tensor:r.tensor})
 }
}
if(process.argv.includes('--generate'))fs.writeFileSync('frontier.json',JSON.stringify({frontier}))
else{
 const given=get('frontier.json').frontier
 assert.equal(given.length,26)
 frontier.forEach((f,i)=>{for(const k of Object.keys(f))assert.deepEqual(given[i][k],f[k])})
 assert.equal(given.length,frontier.length)
}
