import assert from 'node:assert/strict';
import {readFileSync as read,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
const b=read('results/state.bin');
assert.equal(createHash('sha256').update(b.subarray(65)).digest('hex')+'\n',b.subarray(0,65).toString());
const s=JSON.parse(b.subarray(65));
const counts=JSON.parse(read('results/summary.json'));
assert.equal(counts.level,s.n);
assert.deepEqual(s.history,JSON.parse(read('results/levels.json')));
assert.equal(s.history[0].level,7);
assert.equal(s.history[0].open,48);
let last=7, left=48;
for(const h of s.history){
 if(h.level!==last){assert.equal(h.level,last+1);assert.equal(left,0)}
 else assert(h.open<=left);
 last=h.level;left=h.open;
}
const open=s.cases.filter(c=>!c.closed);
assert.equal(counts.open,open.reduce((n,c)=>n+c.weight,0));
assert.equal(left,counts.open);
assert.equal(counts.orbits,open.length);
assert.equal(counts.pending,s.cases.reduce((n,c)=>n+c.cells.length,0));
let pivot=0;
for(const c of s.cases){
 const ids=c.pivot.map(x=>x.p);
 assert.equal(new Set(ids).size,c.anchors);
 assert(ids.every(x=>x>=0&&x<4096));
 assert.equal(c.initial+c.expanded,c.cells.length+c.confirmed+c.rank_cut+c.unknown);
 const prefixes=c.cells.map(x=>String.fromCharCode(...x.path)).sort();
 for(let i=1;i<prefixes.length;i++)assert(!prefixes[i].startsWith(prefixes[i-1]));
 const remain=c.pivot.filter(p=>p.frame<3).length;
 if(c.closed==='pivot')assert.equal(remain,0);
 if(c.closed==='tree')assert.equal(c.cells.length,0);
 if(c.closed==='')assert(c.cells.length>0);
 pivot+=remain;
}
assert.equal(counts.left,pivot);
if(s.n===7)assert.equal(s.cases.reduce((n,c)=>n+c.anchors,0),12137);
if(!process.argv.includes('--fixture')){
 assert.equal(s.seq,s.events.length);
 s.events.forEach((v,i)=>assert.equal(v.id,i+1));
}
const w='results/witness.json';
assert.equal(existsSync(w),s.witness!==null);
if(s.witness){
 const terms=JSON.parse(read(w));
 assert.deepEqual(terms,s.witness);
 assert(terms.length<=31);
 const pairs=[];
 for(let i=0;i<4;i++)for(let j=i;j<4;j++)pairs.push([i,j]);
 const val=([i,j],a,b)=>Number(i===a&&j===b||j===a&&i===b);
 for(const [a,b,c] of terms)assert(a>0&&a<1024&&b>0&&b<1024&&c>0&&c<65536);
 for(const [i,x] of pairs.entries())for(const [j,y] of pairs.entries()){
   let ref=0;
   for(let a=0;a<4;a++)for(let b=0;b<4;b++)for(let h=0;h<4;h++)ref^=(val(x,a,h)&val(y,h,b))<<(a*4+b);
   assert.equal(terms.reduce((z,[a,b,c])=>z^((a>>i&b>>j&1)?c:0),0),ref);
 }
 console.log('Checked all 1600 coefficients, length',terms.length);
}
console.log({level:last,open:left,pivot,events:s.events.length,elapsed:s.elapsed,walks:s.events.filter(x=>x.phase==='Residual flips').reduce((n,x)=>n+x.applied,0)});

const gpu=JSON.parse(read("results/cuda.json"));
const events=s.events.filter(v=>v.phase==='CUDA residual');
assert.deepEqual(gpu,s.gpu);
assert.equal(events.length,gpu.batches);
for(const k of ["flips","verified","plus","kernel_us","wall_ms","overlap_ms"])assert.equal(events.reduce((a,e)=>a+e[k],0),gpu[k]);
const batches=existsSync('results/starts.jsonl')?read("results/starts.jsonl","utf8").trim().split("\n").filter(Boolean).map(z=>JSON.parse(z)):[];
const keys=new Set();
for(const v of batches){
 assert(!keys.has(v.seed));keys.add(v.seed);
 assert.equal(v.starts.length,v.groups.length);
 assert.equal(new Set(v.starts.map(x=>JSON.stringify(x))).size,v.starts.length);
}
for(const v of events){
 const b=batches.find(u=>u.seed===v.seed);
 if(b){
 assert.equal(b.orbit,v.orbit);assert.equal(b.revision,v.revision);assert.deepEqual(b.prefix,v.prefix);
 for(const k of ["sat","pivot","free"])assert.equal(b.groups.filter(z=>z===k).length,v[k+"_starts"]);
 }
}
console.log({gpu,loggedBatches:batches.length,revisions:new Set(events.map(e=>e.revision)).size,paths:new Set(events.map(e=>e.orbit+"-"+e.prefix.join("."))).size});


const screens=s.cases.flatMap(x=>x.pivot.filter(p=>p.screen).map(p=>({orbit:x.code,index:p.p,screen:p.screen})));
assert.deepEqual(screens,JSON.parse(read("results/reductions.json")));
for(const {screen:r} of screens){
 assert(r.checked<=r.total && r.algebraic_cuts<=r.checked);
 assert.equal(r.sat.length,new Set(r.sat.map(x=>x[0])).size);
 for(const [index,result] of r.sat){
   assert(index>=0&&index<r.total);
   assert(["unknown","double_unsat","projected_model"].includes(result));
 }
 if(r.outcome==="excluded"){
   assert(r.checked===r.total&&r.total>0);
   assert.equal(r.total,r.algebraic_cuts+r.sat.filter(x=>x[1]==="double_unsat").length);
 }
}
for(const v of events){
 assert(keys.has(v.seed));
 if("current_min" in v){
   assert(v.current_min<=v.current_median && v.current_median<=v.current_max);
   assert.equal(v.best_residual+v.fixed,v.best_total);
   assert(v.best_total<=v.current_min);
 }
}
if(events.length)assert.equal(gpu.min_total,Math.min(...events.map(v=>v.best_total)));
if(existsSync('results/gpu-hit.json')){
 const hit=JSON.parse(read("results/gpu-hit.json"));
 assert(hit.total<=31 && hit.total===hit.terms.length && hit.total===hit.residual+hit.fixed);
 assert(events.some(v=>v.seed===hit.seed && v.best_total===hit.total));
 assert(s.witness && s.witness.length<=hit.total);
}
console.log({screened:screens.length,closedByScreen:screens.filter(x=>x.screen.outcome==='excluded').length,childSat:screens.reduce((n,x)=>n+x.screen.sat.length,0)});
