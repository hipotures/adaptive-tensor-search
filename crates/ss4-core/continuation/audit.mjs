import fs from 'node:fs'
import {prefixes} from './prefixes.mjs'
import assert from 'node:assert/strict'
import crypto from 'node:crypto'
import {execFileSync} from 'node:child_process'
const read=name=>JSON.parse(fs.readFileSync(name,'utf8'))
const sha=x=>crypto.createHash('sha256').update(x).digest('hex')
// Rust serializes object keys in lexical order, including numeric leaf IDs.
const canonical=v=>v&&typeof v==='object'?(Array.isArray(v)?'['+v.map(canonical).join(',')+']':'{'+Object.keys(v).sort().map(k=>JSON.stringify(k)+':'+canonical(v[k])).join(',')+'}'):JSON.stringify(v)
const unpack=path=>{
 const raw=fs.readFileSync(path,'utf8'),x=JSON.parse(raw)
 const suffix=',"sha":"'+x.sha+'"}'
 assert(raw.startsWith('{"data":')&&raw.endsWith(suffix))
 assert.equal(sha(raw.slice(8,-suffix.length)),x.sha,path)
 return x.data
}
function model(t,terms,cap=17){
 const [a,b,c]=t.dims
 const x=Array(a*b).fill(0)
 assert(terms.length<=cap)
 for(const [u,v,w] of terms){
   assert(u>0&&u<2**a&&v>0&&v<2**b&&w>0&&w<2**c)
   for(let i=0;i<a;i++)for(let j=0;j<b;j++)if((u>>i)&(v>>j)&1)x[i*b+j]^=w
 }
 assert.deepEqual(t.bits,x)
}
const sweep=fs.existsSync('level7.json')
const s=read('results/summary.json')
const cut=r=>['h','flattening','koszul','centroid','quotient'].includes(r.reason)
let refs=[],deep
if(sweep){
 const queue=read('level7.json')
 assert.equal(s.seed,sha(fs.readFileSync('level7.json')))
 assert.equal(s.fixture,process.argv.includes('--fixture'))
 assert.equal(s.queued,11068)
 const names=queue.waves.flat()
 assert.equal(names.length,s.queued)
 assert.equal(new Set([...queue.excluded,...names]).size,11078)
 assert.deepEqual(s.parents.map(p=>p.name),names.slice(0,s.parents.length))
 let first=0
 for(const [i,wave] of queue.waves.entries()){
   if(first>=s.parents.length)break
   const rows=s.parents.slice(first,first+wave.length)
   assert.equal(rows.length,wave.length)
   if(rows.every(p=>p.pending===0)){
     const data=unpack('results/wave-'+String(i).padStart(5,'0')+'.json')
     assert.deepEqual(data,{seed:s.seed,names:wave,rows})
   }else if(first+wave.length<s.parents.length){
     for(const row of rows.filter(p=>p.pending!==0)){
       assert.equal(row.phase,'SAT')
       assert.equal(row.unscreened,0)
       assert.equal(row.pending,row.sat_pending)
     }
   }
   first+=wave.length
 }
}else{
const old=read('seed/summary.json'); refs=read('frontier.json').frontier
assert.equal(s.fixture,old.fixture)
assert.equal(s.fixture,process.argv.includes('--fixture'))
assert.deepEqual(s.parents.map(p=>p.name),old.parents.map(p=>p.name))
deep=unpack('results/deep.json')
assert.equal(deep.seed,sha(fs.readFileSync('frontier.json')))
assert.equal(deep.limit,65536)
assert.equal(deep.checks.length,refs.length)
if(!s.fixture)assert.equal(refs.length,26)
assert.equal(s.dfs_cuts,deep.checks.filter(cut).length)
assert.equal(s.dfs_models,deep.checks.filter(r=>r.model).length)
for(const [i,r] of deep.checks.entries()){
 assert.equal(r.id,i)
 if(r.model)model(refs[i].tensor,r.model)
}
}
function screen(p,base){
 assert([8192,16384].includes(p.size))
 assert.equal(p.size,2**(p.stages[0][2]+p.stages[1][2]))
 const map=Array(p.size).fill(0), hashes=[]
 for(const file of fs.readdirSync(base).filter(x=>x.startsWith('screen-'))){
   const {spec,rows}=unpack(base+file)
   const {offset,count}=spec
   assert.equal(file,'screen-'+String(offset).padStart(5,'0')+'.json')
   assert.equal(offset%1024,0)
   assert.equal(count,s.fixture?64:1024)
   assert.deepEqual(spec,{offset,count,nodes:16384,stages:p.stages,name:p.name})
   assert.equal(rows.length,count)
   for(const [id,state,reason,nodes,hash,w] of rows){
      assert(id>=offset&&id<offset+count&&map[id]===0)
      assert(nodes<=16384)
      assert.equal(cut({reason}),state===1)
      if(state===5){
        assert.equal(reason,'model')
        assert.equal(sha(canonical(w[0])),hash)
        model(w[0],w[1],18)
      }else{
        assert.equal(w,null)
        assert(state===1||([7,10].includes(state)&&['nodes','light','gap','dims'].includes(reason)))
      }
      map[id]=state
      hashes[id]=hash
   }
 }
 assert.deepEqual(map,read(base+'initial.json'))
 for(const [v,k] of [[5,'direct_models'],[0,'unscreened'],[10,'unsupported']])assert.equal(map.filter(x=>x===v).length,p[k])
 return {map,hashes}
}
// The pivot is deleted from the compact coordinates of the factor.
function kernel(mask,id){
 const pivot=mask&-mask, low=pivot-1
 const x=(id&low)|((id&~low)<<1)
 let parity=0
 for(let v=x&mask;v;v&=v-1)parity^=1
 return parity?x:x|pivot
}
const report=[]
// Delegate tensor regeneration for both wire formats to the native verifier.
// The independent JavaScript bookkeeping and witness checks follow below.
if(sweep || s.parents.some(p=>p.capacity_ids?.length||p.capacity_parent)){
 const checker=process.env.SS4_CHECKER||(s.fixture?'../checker':'./checker')
 execFileSync(checker,[sweep?'--audit':'--replay-capacity',...(s.fixture?['--fixture']:[])],{stdio:['ignore','ignore','inherit']})
}
for(const p of s.parents){
 const base='results/'+p.name+'/'
 const {map:expected,hashes}=sweep?screen(p,base):{map:read('seed/'+p.name+'/map.json')}
 const c={reopened:0,repaired:0,resumed:0,deferred:0,attempts:0,checked:0,models:0,limits:0,switched:0,by_switch:0,by_sat:0,sat:0,unknown:0,sat_cuts:0}
 let satLeft=0
 const blocked=[],capacity=[]
 const cuts=()=>expected.filter(v=>v>=1&&v<=4||v===6).length
 assert.equal(p.before,cuts())
 for(const [,rec] of prefixes(base)){
   const {id,axis,attempts}=rec
   assert.equal(rec.name,p.name)
   if(sweep)assert.equal(rec.hash,hashes[id])
   assert([7,8].includes(expected[id]))
   const warm=expected[id]===8
   if(warm)c.reopened++;else c.resumed++
   assert(attempts.length>0&&attempts.length<=3)
   c.switched+=Number(attempts.length>1)
   const masks=new Set()
   const viable=attempts.map((a,i)=>[i,a]).filter(([,a])=>!a.models.length&&a.outstanding.length).sort((a,b)=>a[1].outstanding.length-b[1].outstanding.length)
   let closed=false,models=0,satUsed=false
   for(const [j,a] of attempts.entries()){
      const [mode,mask,width]=a.stage
      assert.equal(mode,axis);assert.equal(a.size,2**width);assert(a.size<=256&&mask>0&&mask<2*a.size)
      assert(!masks.has(mask));masks.add(mask)
      assert.equal(a.size,a.inherited+a.checks.length)
      if(a.inputs_sha256)assert(!warm && attempts.length===1 && a.checks.every(cut))
      else assert.equal(a.checks.length,a.inputs.length)
      if(warm&&j===0){
        const ids=refs.map((v,k)=>[v,k]).filter(([v])=>v.parent===p.name&&v.ab===id).sort(([a],[b])=>a.leaf-b.leaf)
        assert(ids.length>0)
        assert.equal(a.checks.length,ids.length)
        for(const [k,[ref,index]] of ids.entries()){
          assert.deepEqual(a.checks[k],{...deep.checks[index],id:ref.leaf})
          assert.equal(a.inputs[k],sha(canonical(ref.tensor)))
          if(ref.stage)assert.deepEqual(a.stage,ref.stage)
        }
      }else{
        assert.equal(a.inherited,0)
        assert(a.checks.every((r,i)=>r.id===i))
      }
      for(const [key,[from,id]] of Object.entries(a.sources??{})){
        const src=attempts.slice(0,j).find(x=>x.stage[1]===from)
        assert(src && src.size===a.size && src.stage[0]===mode)
        const dest=a.checks[Number(key)], row=src.checks.find(r=>r.id===id)
        assert(dest && String(dest.id)===key && row && cut(row) && cut(dest))
        assert.equal(kernel(mask,dest.id),kernel(from,id))
        assert.equal(dest.reason,row.reason)
        assert.equal(dest.nodes,0)
      }
      c.attempts++;c.checked+=a.checks.length
      const unresolved=[],witnesses=[]
      for(const [k,r] of a.checks.entries()){
        assert(r.nodes<=65536)
        if(cut(r)){assert.equal(r.model,null);continue}
        const t=a.witnesses[r.id]
        assert.equal(a.inputs[k],sha(canonical(t)))
        if(r.model){assert.equal(r.reason,'model');model(t,r.model);witnesses.push(r.id)}
        else{assert(['nodes','gap','dims','light'].includes(r.reason));unresolved.push(r.id)}
      }
      assert.deepEqual(unresolved,a.outstanding)
      assert.deepEqual(witnesses,a.models)
      models+=witnesses.length;c.limits+=unresolved.length
      const algebra=a.algebra??{}
      const left=unresolved.filter(i=>!Object.hasOwn(algebra,i))
      let local=0
      for(const [i,z] of Object.entries(algebra)){
        assert(unresolved.includes(Number(i)))
        if(z.Model){model(a.witnesses[i],z.Model);models++;local++}
        else assert(['RetryV1','CosetV1','CoverV1'].includes(z))
      }
      let confirmed=0
      if(a.sat.length){
        assert(!satUsed);satUsed=true
        assert.equal(j,viable[0][0])
        assert.equal(attempts.length,3)
      }
      for(const z of a.sat){
         c.sat++
         assert.equal(z.index,left[confirmed])
         if(z.native==='unsat'&&z.chain==='unsat'){confirmed++;c.sat_cuts++}
         else{
           assert(z===a.sat.at(-1))
           if(z.native==='model'){model(a.witnesses[z.index],z.model);models++}
           else{assert(z.native==='unknown'||z.native==='unsat'&&z.chain==='unknown');c.unknown++}
         }
      }
      if(!witnesses.length&&!local&&confirmed===left.length){
        assert(!closed)
        assert(j+1===attempts.length || a.sat.length || Object.keys(algebra).length)
        closed=true
        if(j>0)c.by_switch++
        if(confirmed)c.by_sat++
      }
   }
   c.models+=models
   if(rec.capacity){
     assert(!closed&&(!satUsed||rec.engine===3))
     capacity.push(id)
     closed=true
   }
   if(closed&&warm)c.repaired++
   if(!closed){assert.equal(attempts.length,3);c.deferred++;blocked.push(id)}
   if(rec.prefix_model){
     assert(!closed&&!satUsed)
     assert.equal(sha(canonical(rec.prefix_model.input)),rec.hash)
     model(rec.prefix_model.input,rec.prefix_model.terms,18)
   }
   if(!closed&&!rec.prefix_model&&viable.length){
     const a=viable[0][1]
     if(!Object.values(a.algebra??{}).some(x=>x.Model)&&a.sat.length<a.outstanding.length-Object.keys(a.algebra??{}).length&&a.sat.every(z=>z.native==='unsat'&&z.chain==='unsat'))satLeft++
   }
   expected[id]=closed?6:(models||rec.prefix_model)?9:8
 }
 for(const [key,n] of Object.entries(c))assert.equal(p.stats[key],n,p.name+' '+key)
 assert.deepEqual(expected,read(base+'map.json'))
 assert.equal(cuts(),p.cuts)
 assert.deepEqual(capacity.sort((a,b)=>a-b),[...(p.capacity_ids??[])].sort((a,b)=>a-b))
 assert.equal(p.phase==='Closed',p.cuts===(p.size??16384)||!!p.capacity_parent)
 if(sweep){
   const skipped=p.bypassed??0
   assert(Number.isSafeInteger(skipped)&&skipped>=0)
   if(skipped){
     assert(!s.fixture && p.adaptive_capacity===true && p.nested_capacity===true && p.capacity_parent)
     assert.equal(p.pending,0)
     assert.equal(p.unscreened,0)
     assert(p.held_directions.length<=2)
     for(const [id,state] of expected.entries())if(state===7){
       const [outer,inner]=p.stages[0][0]===0?[id%32,id>>5]:[id>>5,id%32]
       assert(outer>=Math.min(32,2**p.stages[0][2]/8))
       assert(p.held_directions.includes(inner))
     }
   }
   if(p.sat_pending!=null)assert.equal(p.sat_pending,p.capacity_parent?0:satLeft)
   const unvisited=p.pending-(p.sat_pending??0)
   assert.equal(unvisited+skipped,expected.filter(x=>x===0||x===7).length)
   assert.equal(p.cuts+unvisited+skipped+c.deferred+p.direct_models+p.unsupported,p.size)
 }else if(!s.fixture)assert.equal(p.cuts+p.pending+c.deferred,16384)
 report.push({name:p.name,phase:p.phase,gain:p.cuts-p.before,pending:p.pending,...(sweep&&p.bypassed!=null?{bypassed:p.bypassed}:{}),blocked,...c})
}

// CPU trials with the parallel worker pool record durable completions.
if (s.runtime) {
 const rt=s.runtime
 assert.equal(rt.tasks.length,rt.workers)
 const processed=report.reduce((n,p)=>n+p.reopened+p.resumed,0)
 assert.equal(rt.saved+rt.replayed+(s.prior_records??0),processed)
 assert.equal(rt.tasks.reduce((n,x)=>n+x,0),rt.saved+rt.replayed)
 if(rt.gpu){
   const lines=name=>fs.readFileSync('results/'+name+'.jsonl','utf8').trim().split('\n').map(x=>JSON.parse(x))
   const starts=lines('starts'),events=lines('cuda').slice(-rt.gpu.batches)
   const bySeed=new Map(starts.map(x=>[x.seed,x]))
   assert.equal(starts.length,bySeed.size)
   const seen=new Set()
   for(const batch of starts)for(const terms of batch.starts){
     const key=JSON.stringify(terms)
     assert(!seen.has(key));seen.add(key)
   }
   assert.equal(events.length,rt.gpu.batches)
   assert.equal(new Set(events.map(e=>e.seed)).size,events.length)
   for(const e of events){
     const b=bySeed.get(e.seed)
     assert.equal(e.orbit,b.orbit)
     assert.equal(e.revision,b.revision)
     assert.equal(e.fixed,9)
     assert.equal(e.walkers,4096)
     assert.equal(e.best_total,e.fixed+e.best_residual)
     assert(e.best_total<=e.current_min && e.current_min<=e.current_median && e.current_median<=e.current_max)
     assert(e.verified>0)
     for(const pivot of b.pivots)assert(s.parents.some(p=>p.name===e.orbit+'-'+pivot))
   }
   assert.equal(rt.gpu.flips,events.reduce((a,e)=>a+e.flips,0))
   assert.equal(rt.gpu.kernel_us,events.reduce((a,e)=>a+e.kernel_us,0))
   assert.equal(rt.gpu.best,Math.min(...events.map(e=>e.best_total)))
   assert.equal(rt.gpu.hit,rt.gpu.best<=31)
   assert.equal(rt.gpu.hit,fs.existsSync('results/gpu-hit.json'))
   if(rt.gpu.hit){
     const hit=read('results/gpu-hit.json'),terms=read('results/witness.json')
     assert.deepEqual(hit.terms,terms)
     assert.equal(terms.length,rt.gpu.best)
     assert(events.some(e=>e.seed===hit.seed&&e.best_total===terms.length))
     const pairs=[]
     for(let i=0;i<4;i++)for(let j=i;j<4;j++)pairs.push([i,j])
     const val=([i,j],a,b)=>Number(i===a&&j===b||j===a&&i===b)
     for(const [a,b,c] of terms)assert(a>0&&a<1024&&b>0&&b<1024&&c>0&&c<65536)
     for(const [i,x] of pairs.entries())for(const [j,y] of pairs.entries()){
       let ref=0
       for(let a=0;a<4;a++)for(let b=0;b<4;b++)for(let h=0;h<4;h++)ref^=(val(x,a,h)&val(y,h,b))<<(a*4+b)
       assert.equal(terms.reduce((z,[a,b,c])=>z^((a>>i&b>>j&1)?c:0),0),ref)
     }
   }
 }
}
console.log(JSON.stringify(report))
