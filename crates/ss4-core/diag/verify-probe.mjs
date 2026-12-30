import fs from 'node:fs'
import assert from 'node:assert/strict'
const rows=fs.readFileSync('results/children.jsonl','utf8').trim().split('\n').map(l=>JSON.parse(l))
const cuts=rows.filter(x=>x.reason==='excluded')
assert.equal(cuts.length,1)
const [x]=cuts
assert.deepEqual(x.dims,[4,10,14])
const hist=[0,0,0,0,0]
for(let u=0;u<16384;u++){
 const v=[0,0,0,0]
 for(let i=0;i<40;i++){
  let z=x.bits[i]&u
  while(z){v[Math.floor(i/10)]^=1<<(i%10); z&=z-1}
 }
 let rank=0
 for(let col=0;col<10;col++){
  const p=v.findIndex((a,i)=>i>=rank && (a>>col)&1)
  if(p<0)continue
  ;[v[rank],v[p]]=[v[p],v[rank]]
  for(let j=rank+1;j<4;j++) if((v[j]>>col)&1)v[j]^=v[rank]
  rank++
 }
 hist[rank]++
}
assert.deepEqual(hist.slice(0,3),[1,0,0])
console.log('Verified isolated exclusion',x.orbit,x.index,x.child,hist)
for(const a of [4,3]){
 const m=2**a,n=1024,rand=(2**14-1)*((m-1)*(n-1)+(m-1)*(m-2)*(n-1)*(n-2)/6)/(2**(10*a)-1)
 const group=rows.filter(x=>x.dims[0]===a)
 console.log({a,rand})
 for(const [k,r] of Object.entries({all:group,first:group.filter(x=>x.child<5),late:group.filter(x=>x.child>=5)})){
 const avg=r.reduce((a,x)=>a+x.rank1+x.rank2,0)/r.length
 console.log(k,r.length,avg,avg/rand,Object.entries(Object.groupBy(r,x=>x.reason)).map(([k,v])=>[k,v.length]))
 }
}
