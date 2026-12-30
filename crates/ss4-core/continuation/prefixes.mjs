// Independent reader for sealed legacy files and indexed prefix packs.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import crypto from 'node:crypto'

export function* prefixes(base) {
 const file=base+'prefixes.bin'
 const seen=new Set()
 function decode(raw,id){
   const {data,sha}=JSON.parse(raw)
   const suffix=',"sha":"'+sha+'"}'
   assert(raw.startsWith('{"data":')&&raw.endsWith(suffix))
   assert.equal(crypto.createHash('sha256').update(raw.slice(8,-suffix.length)).digest('hex'),sha)
   assert.equal(data.id,id)
   assert(!seen.has(id))
   seen.add(id)
   return data
 }
 if(fs.existsSync(file)){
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
       const rec=decode(get(size).toString('utf8'),id)
       yield [file+'#'+id,rec]
       offset+=size
     }
     assert.equal(fs.fstatSync(fd).size,offset)
   } finally { fs.closeSync(fd) }
 }
 for(const name of fs.readdirSync(base).filter(x=>x.startsWith('prefix-'))){
   const id=Number(/^prefix-(\d{5})\.json$/.exec(name)[1])
   yield [base+name,decode(fs.readFileSync(base+name,'utf8'),id)]
 }
}
