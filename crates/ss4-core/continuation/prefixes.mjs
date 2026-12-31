// Independent reader for sealed legacy files and indexed prefix packs.
import fs from 'node:fs'
import {inflateSync} from 'node:zlib'
import assert from 'node:assert/strict'
import crypto from 'node:crypto'

export function* prefixes(base) {
 const original=base+'prefixes.bin'
 const updates=base+'updates.bin'
 assert(!fs.existsSync(updates)||fs.existsSync(original))
 const seen=new Set()
 function decode(raw,id){
   const {data,sha}=JSON.parse(raw)
   const suffix=',"sha":"'+sha+'"}'
   assert(raw.startsWith('{"data":')&&raw.endsWith(suffix))
   assert.equal(crypto.createHash('sha256').update(raw.slice(8,-suffix.length)).digest('hex'),sha)
   if(data.all_cut_v1){
     const {name,id:index,hash,stage,reasons,nodes,inputs_sha256,ms}=data.all_cut_v1
     assert.equal(index,id)
     assert.equal(Object.keys(data).length,1)
     const [axis,,width]=stage,size=2**width
     assert(width<=8 && reasons.length===size && nodes.length===size)
     assert(/^[0-4]+$/.test(reasons) && /^[0-9a-f]{64}$/.test(inputs_sha256))
     const checks=[...reasons].map((c,i)=>({reason:['h','quotient','flattening','koszul','centroid'][Number(c)],id:i,nodes:nodes[i],model:null}))
     assert(!seen.has(id))
     seen.add(id)
     return {name,id,hash,axis,ms,engine:1,attempts:[{stage,size,inherited:0,checks,inputs_sha256,witnesses:{},sat:[],models:[],outstanding:[]}]}
   }
   assert.equal(data.id,id)
   assert(!seen.has(id))
   seen.add(id)
   return data
 }
 for(const file of [updates,original])if(fs.existsSync(file)){
   const fd=fs.openSync(file,'r')
   try {
     const get=(size)=>{
       const b=Buffer.alloc(size)
       assert.equal(fs.readSync(fd,b),size)
       return b
     }
     const header=get(8+16384*4)
     assert.equal(header.toString('ascii',0,8),'SS4PFX01')
     let offset=header.length
     for(let id=0;id<16384;id++){
       const size=header.readUInt32LE(8+4*id)
       if(!size)continue
       const bytes=get(size)
       offset+=size
       if(file===original&&seen.has(id))continue
       const rec=decode((bytes[0]===123?bytes:inflateSync(bytes,{maxOutputLength:16<<20})).toString('utf8'),id)
       yield [file+'#'+id,rec]
     }
     assert.equal(fs.fstatSync(fd).size,offset)
   } finally { fs.closeSync(fd) }
 }
 for(const name of fs.readdirSync(base).filter(x=>x.startsWith('prefix-'))){
   const id=Number(/^prefix-(\d{5})\.json$/.exec(name)[1])
   yield [base+name,decode(fs.readFileSync(base+name,'utf8'),id)]
 }
}
