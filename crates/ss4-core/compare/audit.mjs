import fs from 'node:fs'
import assert from 'node:assert/strict'
const get=f=>fs.readFileSync(f,'utf8')
const lines=f=>get(f).trim().split('\n').map(l=>JSON.parse(l))
const id=x=>[x.orbit,x.index].join('/')
const code=x=>[id(x),x.arm].join('/')
const fixture=process.argv.includes('--fixture')
const selected=JSON.parse(get('selected.json')).slice(0,fixture?2:40)
const input=new Map(selected.map(x=>[id(x),x.screen]))
assert.equal(input.size,selected.length)
const old=new Map(lines('baseline.jsonl').map(x=>[id(x)+'/'+x.child,x]))
const plans=JSON.parse(get('results/plans.json'))
const stats=JSON.parse(get('results/summary.json'))
assert.equal(stats.fixture,fixture)
const records=lines('results/children.jsonl')
assert.equal(records.length,fixture?20:30720)
assert.equal(plans.length,input.size*2)
assert.equal(new Set(plans.map(code)).size,plans.length)
const rows=Object.groupBy(records,code)
function verify(x){
 const [a,b,c]=x.dims
 assert(x.model.length<=x.goal)
 const result=Array(a*b).fill(0)
 for(const [u,v,w] of x.model){
 assert(u>0&&u<2**a&&v>0&&v<2**b&&w>0&&w<2**c)
 for(let i=0;i<a;i++)for(let j=0;j<b;j++)if((u>>i)&(v>>j)&1)result[i*b+j]^=w
 }
 assert.deepEqual(result,x.bits)
}
for(const p of plans){
 const r=rows[code(p)], s=input.get(id(p))
 assert.equal(p.goal,s.goal)
 assert.equal(r.length,fixture?5:s.total)
 assert.equal(p.visited,r.length)
 assert.equal(new Set(r.map(x=>x.child)).size,r.length)
 assert.equal(p.covers,r.filter(x=>x.reason==='cover').length)
 assert.equal(p.excluded,r.filter(x=>['bound','excluded'].includes(x.reason)).length)
 assert.equal(p.closed,p.excluded===p.nominal&&p.visited===p.nominal)
 if(p.arm===1){
 assert(new Set(p.stages.map(x=>x[0])).size>=2)
 assert.equal(p.nominal,2**p.stages.reduce((a,x)=>a+x[2],0))
 assert(p.visited<p.nominal&&!p.closed)
 }else assert.equal(p.nominal,s.total)
 for(const x of r){
 assert(x.child>=0&&x.child<p.nominal)
 assert.equal(x.goal,p.goal)
 assert.equal(x.reason==='cover',!!x.model)
 if(x.model)verify(x)
 if(!x.arm){
 const y=old.get(id(x)+'/'+x.child)
 assert.deepEqual(x.bits,y.bits);assert.deepEqual(x.dims,y.dims)
 assert.equal(x.low,y.rank1+y.rank2)
 if(y.reason==='excluded')assert(['bound','excluded'].includes(x.reason))
 }else for(let j=0n;j<4n;j++)assert.notEqual(BigInt(x.child),(j*0x9e3779b97f4a7c15n+0x356bn)%BigInt(p.nominal))
 }
}
for(const [i,g] of stats.groups.entries()){
 const match=x=>x.arm+2*(18-x.goal)===i
 const ps=plans.filter(match),r=records.filter(match)
 assert.equal(g.visited,r.length);assert.equal(g.plans,ps.length)
 assert.equal(g.closed,ps.filter(x=>x.closed).length)
 for(const k of ['cover','excluded','bound','nodes','light','dims','gap','unavailable'])assert.equal(g[k],r.filter(x=>x.reason===k).length)
 const low=r.filter(x=>x.low!=null).map(x=>x.low).sort((a,b)=>a-b)
 console.log(g.group,JSON.stringify({counts:g,plansWithCover:ps.filter(x=>x.covers>0).length,nominal:ps.reduce((a,x)=>a+x.nominal,0),meanLow:low.reduce((a,b)=>a+b,0)/low.length,medianLow:low[low.length>>1],elapsedMs:ps.reduce((a,x)=>a+x.wall_us+x.pilot_us,0)/1000}))
}
