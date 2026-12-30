import fs from 'node:fs'
const d=JSON.parse(fs.readFileSync('continuation/probe.json'))
d.title='SS4 · Level 7 · 11,068 remaining parents'
d.session.title='SS4 · Level 7 · Three residual orbits'
d.description='Continuation from v10.3 with ten later parent exclusions inherited separately. Each wave takes one pivot per available orbit. A complete grid or a verified parent implication closes a pivot. Cell models are local. Only CUDA walks on original residuals can supply a full witness here. Counts include prior waves. GPU counters and new files refer to this run.'
d.widgets=d.widgets.filter(w=>['gpuorbit','gpubest','gpucurrent','gpuflips','rankPlot','atlas','parents'].includes(w.id))
d.widgets.find(x=>x.id==='atlas').title='Active wave · B images without an exclusion per A image · last snapshot'
d.widgets.find(x=>x.id==='parents').title='Most recent 12 parents · pending includes unscreened cells'
d.datasets=d.datasets.filter(x=>['device','ranks','matrix'].includes(x.id))
const fields={phase:'Phase',closed:'New parents excluded',completed:'Parents processed',remaining:'Parents to process',screened:'AB images screened',cuts:'AB cells excluded',deferred:'Processed cells without exclusion',proofs:'Nested parent exclusions',checked:'B leaf checks',capacity:'Prefix capacity cuts',sat:'SAT checks',saved:'New prefix records'}
function dataset(id,fields,str=[],mode='snapshot'){d.datasets.push({id,mode,dimensions:Object.entries(fields).map(([id,label])=>str.includes(id)?{id,label,type:'string',domain:'categorical'}:{id,label,type:'integer',domain:'discrete',quantization:1,min:0,max:null})})}
dataset('metrics',fields,['phase'])
dataset('detail',{parent:'Orbit and pivot',phase:'Status',size:'Grid size',before:'Direct cuts',cuts:'Excluded',left:'Pending',open:'Without cut',capacity:'Multiplicity',sat:'SAT',unknown:'Inconclusive'},['parent','phase'])
dataset('trace',{s:'Seconds',completed:'Processed',closed:'Excluded',screened:'Screened',cuts:'Cuts'},[],'append')
for(const [id,title] of Object.entries(fields))d.widgets.push({id,kind:'kpi',title,datasets:['metrics'],field:id,reduce:'last'})
for(const [id,title,ys] of [['progress','Parents · cumulative',['completed','closed']],['cells','AB images · cumulative',['screened','cuts']]]){
 d.widgets.push({id,title,kind:'chart',datasets:['trace'],option:{legend:{},xAxis:{type:'value',name:'Seconds'},yAxis:{type:'value',min:0,minInterval:1},series:ys.map((y,i)=>({name:fields[y],type:'line',datasetIndex:0,encode:{x:'s',y},showSymbol:false,step:'end',lineStyle:{type:i?'dashed':'solid'}}))}})
}
d.layout=[{title:'Level 7 · conditional on inherited exclusions',panels:[{title:'Queue',columns:4,widgets:Object.keys(fields)},{title:'Coverage',columns:2,widgets:['progress','cells']},{title:'Unprojected residuals · 4096 walkers',columns:4,widgets:['gpuorbit','gpubest','gpucurrent','gpuflips']},{title:'Full rank',columns:1,widgets:['rankPlot']},{title:'Orbit and pivot detail',columns:1,widgets:['parents','atlas']}]}]
fs.writeFileSync('level7/probe.json',JSON.stringify(d,null,2))
