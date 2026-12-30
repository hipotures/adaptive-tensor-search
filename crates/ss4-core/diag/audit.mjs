import fs from 'node:fs';
import assert from 'node:assert/strict';
const read=f=>fs.readFileSync('results/'+f,'utf8');
const lines=f=>read(f).trim().split('\n').map(l=>JSON.parse(l));
const s=JSON.parse(read('summary.json')), plans=JSON.parse(read('selected.json'));
const fixture=process.argv.includes('--fixture');
assert.equal(s.fixture,fixture);
const rows=lines('children.jsonl'), checks=lines('sat.jsonl');
assert.deepEqual(checks,s.checks);
const id=x=>[x.orbit,x.index].join('/');
const key=x=>id(x)+'/'+x.child;
const m=new Map(plans.map(x=>[id(x),x.screen]));
assert.equal(m.size,40);
const seen=new Map();
function verify(r){
 const [a,b,c]=r.dims;
 assert(r.model.length<=r.goal);
 const bits=Array(a*b).fill(0);
 for(const [x,y,z] of r.model){
 assert(x>0 && x<2**a && y>0 && y<2**b && z>0 && z<2**c);
 for(let i=0;i<a;i++)for(let j=0;j<b;j++)if((x>>i)&(y>>j)&1)bits[i*b+j]^=z
 }
 assert.deepEqual(bits,r.bits)
}
for(const r of rows){
 const p=m.get(id(r));assert.equal(r.goal,p.goal);assert(!seen.has(key(r)));
 assert(r.child>=0&&r.child<p.total);
 assert.equal(!!r.model,r.reason==='cover');
 if(r.model)verify(r);
 assert(Number.isInteger(r.rank1+r.rank2)&&r.rank1+r.rank2<16384);
 seen.set(key(r),r)
}
for(const [i,g] of [18,17].entries()){
 const block=rows.filter(r=>r.goal===g),stats=s.groups[i];
 assert.equal(block.length,fixture?5:g===18?5120:10240);
 assert.equal(block.length,stats.visited);
 assert.equal(stats.plans,fixture?0:20);
 assert.equal(checks.filter(c=>c.goal===g).length,fixture?1:5);
 for(const k of ['light','cover','nodes','excluded','gap','dims','bound'])assert.equal(stats[k],block.filter(r=>r.reason===k).length);
 const low=block.map(r=>r.rank1+r.rank2).sort((a,b)=>a-b);
 console.log({goal:g,stats,nonzeroRankLE2:[low[0],low[low.length>>1],low.at(-1)],mean:low.reduce((a,b)=>a+b)/low.length})
}
assert.equal(new Set(checks.map(id)).size,checks.length);
for(const c of checks){
 const r=seen.get(key(c)); for(const f of ['dims','bits','goal','reason'])assert.deepEqual(c[f],r[f]);
 assert.equal(!!c.model,c.result==='sat'); if(c.model)verify(c);
 if(c.result==='double_unsat')assert(c.review&&c.primary==='unsat'&&c.reason!=='cover');
 console.log(key(c),c.reason,c.result,c.ms)
}
