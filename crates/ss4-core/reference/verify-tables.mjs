import {createHash} from 'node:crypto';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const read=f=>fs.readFileSync(f,'utf8');
const triples=Array.from(read('../src/prior/ss4_residual_v9.rs').matchAll(/\((0x[0-9a-f]{3}), (0x[0-9a-f]{3}), (0x[0-9a-f]{4})\)/gi),m=>m.slice(1).map(Number));
assert.equal(triples.length,32);
const pairs=Array.from({length:16},(_,i)=>[i>>2,i%4]).filter(([a,b])=>a<=b);
const unit=([a,b],x,y)=>Number((x===a&&y===b)||(x===b&&y===a));
for(let u=0;u<10;u++)for(let v=0;v<10;v++){
 let out=0;
 for(let a=0;a<4;a++)for(let b=0;b<4;b++)for(let t=0;t<4;t++)
    out^=(unit(pairs[u],a,t)&unit(pairs[v],t,b))<<(a*4+b);
 let got=0;
 for(const [x,y,z] of triples)if((x>>u&1)&&(y>>v&1))got^=z;
 assert.equal(got,out);
}
const fixed=triples.filter(x=>x[2]&0x8421);
assert.equal(fixed.length,16);
function perms(a){return a.length===0?[[]]:a.flatMap(t=>perms(a.filter(x=>x!==t)).map(rest=>[t,...rest]));}
const actions=perms([0,1,2,3]).map(p=>{
 const pm=n=>pairs.reduce((x,[a,b],k)=>x|((n>>k&1)<<pairs.findIndex(pair=>unit(pair,p[a],p[b]))),0);
 const map=fixed.map(([a,b,c])=>{
    let d=0;
    for(let i=0;i<16;i++)d|=((c>>i)&1)<<(4*p[i>>2]+p[i%4]);
    return fixed.findIndex(([A,B,C])=>pm(a)===A&&pm(b)===B&&d===C);
 });
 assert.equal(new Set(map).size,16);assert.ok(!map.includes(-1));return map;
});
const pop=n=>n.toString(2).split('1').length-1;
const cases=[new Map(),new Map()];
let total=[0,0],single=[0,0],threepairs=0;
for(let mask=0;mask<65536;mask++){
 const k=pop(mask)-6;if(k!==0&&k!==1)continue;
 total[k]++;
 const idx=fixed.map((_,i)=>i).filter(i=>(mask>>i)&1);
 const counts=[0,5,10,15].map(b=>idx.filter(i=>fixed[i][2]>>b&1).length).filter(Boolean).sort().join('+');
 if(counts.split('+').includes("1")){single[k]++;continue;}
 if(counts==='2+2+2'){threepairs++;continue;}
 const rep=actions.map(p=>idx.map(i=>p[i].toString(16)).sort().join('')).sort()[0];
 const data=cases[k].get(rep)??[counts,0];assert.equal(data[0],counts);
 data[1]++;cases[k].set(rep,data);
}
const table=f=>read(f+'.tsv').trim().split('\n').slice(1).map(s=>s.split('\t'));
const rows=table('TABLE'),sum=rows.pop();
const totals=Array(8).fill(0);
for(const [id,...x] of rows){
 const r=x.map(Number);
 assert.equal(cases[0].get(id)[1],r[0]);cases[0].delete(id);
 assert.equal(r[4],r[5]+r[6]);assert.equal(r[7],0);
 r.forEach((v,k)=>totals[k]+=v);
}
assert.deepEqual(totals,sum.slice(1).map(Number));
for(const [p,id,n] of table('NEXT')){
 assert.deepEqual(cases[1].get(id),[p,Number(n)]);cases[1].delete(id);
}
assert.ok(cases.every(c=>c.size===0));
assert.deepEqual(total,[8008,11440]);assert.deepEqual(single,[6976,9664]);assert.equal(threepairs,864);
console.log({validatedCoefficients:1600,total,single,threepairs,totals});
const next = new Map(table("NEXT").map(([type,id,n])=>[id,[type,+n]]));
const family = table("FAMILY");
const pending = table("OPEN");
assert.deepEqual(pending,family.filter(row=>row[15]!=="excluded"));
let checked=0, excluded=0, points=0, unresolved=0;
const counts=new Map();
for(const row of family){
  const [id,type]=row;
  const [n,k,lines,local,limited,live,_,incomplete,models,bad,exhausted,open,stop]=row.slice(2,15).map(Number);
  assert.deepEqual(next.get(id),[type,n]);next.delete(id);
  assert.equal(k,type==="3+4"?4096:262144);
  assert.ok(k>=lines&&lines>=local&&local>=live&&local>=limited&&open>=stop&&live>=incomplete);
  assert.equal(models,bad+exhausted+open);
  assert.equal(incomplete+open===0,row[15]==="excluded");

  counts.set(row[15],(counts.get(row[15])??0)+1);
  checked+=n;points+=k;
  if(row[15]==="excluded")excluded+=n;else unresolved+=n;
}
if(counts.has('witness')){
   const id=family.find(row=>row[15]==='witness')[0];
   const witness=read("witness-"+id+".txt").trim().split("\n").map(line=>line.split(" ").map(Number));
   assert.ok(witness.length<=31);
   for(let u=0;u<10;u++)for(let v=0;v<10;v++){
      const evalTerms=ts=>ts.reduce((acc,[x,y,z])=>(x>>u&1)&&(y>>v&1)?acc^z:acc,0);
      assert.equal(evalTerms(witness),evalTerms(triples));
   }
   console.log("Verified witness",id,witness.length);
}else{
   assert.equal(next.size,0);
   assert.deepEqual([family.length,checked,points],[81,1776,20459520]);
   assert.equal(9664+excluded+unresolved,11440);
}
console.log({counts,checked,points,excluded,unresolved});

// Pin the sorted lists imported from the v9 run, including their membership.
const skip=JSON.parse(read('excluded.json'));
assert.deepEqual(Object.keys(skip),pending.map(row=>row[0]));
const lists={};
for(const row of pending){
  const id=row[0];
  const closed=new Set(skip[id]);
  assert.equal(closed.size,skip[id].length);
  lists[id]=Array.from({length:4096},(_,i)=>i).filter(i=>!closed.has(i));
  assert.equal(lists[id].length,Number(row[9]));
  assert.equal(lists[id].length+closed.size,4096);
}
const digest=createHash('sha256').update(JSON.stringify(lists)).digest('hex');
assert.equal(digest,'dfe5191695f86f229ee11e4ae1ee43658f090fedba655d6d80d904b71bd477ab');
