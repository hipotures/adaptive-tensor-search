import fs from 'node:fs'
const d=JSON.parse(fs.readFileSync('continuation/probe.json'))
d.title='SS4 · Level 7'
d.session.title='SS4 · Three orbits'
d.description='11,068 parents, conditional on inherited exclusions. Each wave takes one pivot per available orbit. A full grid or a verified parent implication closes a pivot. SAT queue counts deferred prefixes, SAT parents counts distinct parents waiting, and SAT checks counts leaf checks including reuse. SAT avoided counts new prefix proofs from the extra algebraic pass in this run. Pending also includes unscreened cells. The heatmap shows B images without an exclusion per A image. Local models are not full witnesses. GPU ranks refer to original residuals. GPU counters and saved records cover this run. GPU flips and B checks use decimal prefixes (M = million, G = billion, T = trillion).'
const titles={gpuorbit:'GPU orbit',gpubest:'Best rank',gpucurrent:'Batch min',gpuflips:'GPU flips',rankPlot:'GPU rank · target 31',atlas:'Uncut B per A',parents:'Last 12 parents'}
d.widgets=d.widgets.filter(w=>Object.hasOwn(titles,w.id))
for(const w of d.widgets)w.title=titles[w.id]
const rank=d.widgets.find(w=>w.id==='rankPlot').option
rank.xAxis.name='s'
rank.series.forEach((s,i)=>s.name=i?'Batch min':'Best')
d.datasets=d.datasets.filter(x=>['device','ranks','matrix'].includes(x.id))
const fields={phase:'Phase',closed:'Closed',completed:'Processed',remaining:'Remaining',screened:'AB screened',cuts:'AB cuts',deferred:'No cut',proofs:'Parent cuts',checked:'B checks',capacity:'Cap. cuts',sat:'SAT checks',saved:'New records'}
const sat={queued:'SAT queue',waiting:'SAT parents',avoided:'SAT avoided'}
function dataset(id,fields,str=[],mode='snapshot'){d.datasets.push({id,mode,dimensions:Object.entries(fields).map(([id,label])=>str.includes(id)?{id,label,type:'string',domain:'categorical'}:{id,label,type:'integer',domain:'discrete',quantization:1,min:0,max:null})})}
dataset('metrics',fields,['phase'])
// Keep the raw integers available separately from the compact KPI text.
dataset('counterLabels',{flips:'GPU flips',checked:'B checks'},['flips','checked'])
d.datasets.at(-1).dimensions.find(x=>x.id==='flips').nullable=true
dataset('satStatus',sat)
dataset('satLeaders',{parent:'Parent',queued:'Prefixes'},['parent'])
dataset('detail',{parent:'Parent',phase:'Status',size:'Size',before:'Direct',cuts:'Cuts',left:'Pending',open:'No cut',capacity:'Cap.',sat:'SAT',unknown:'Unknown'},['parent','phase'])
dataset('trace',{s:'Seconds',completed:'Processed',closed:'Closed',screened:'Screened',cuts:'Cuts'},[],'append')
dataset('satTrace',{s:'Seconds',queued:'Prefixes'},[],'append')
for(const [id,title] of Object.entries({...fields,...sat}))d.widgets.push({id,kind:'kpi',title,datasets:[id in sat?'satStatus':'metrics'],field:id,reduce:'last'})
for(const w of d.widgets)if(['gpuflips','checked'].includes(w.id))w.datasets=['counterLabels']
for(const [id,title,ys] of [['progress','Parents',['completed','closed']],['cells','AB images',['screened','cuts']],['backlog','SAT queue · prefixes',['queued']]]){
 d.widgets.push({id,title,kind:'chart',datasets:[id==='backlog'?'satTrace':'trace'],option:{legend:{show:ys.length>1},xAxis:{type:'value',name:'s'},yAxis:{type:'value',min:0,minInterval:1},series:ys.map((y,i)=>({name:fields[y]??sat[y],type:'line',datasetIndex:0,encode:{x:'s',y},showSymbol:false,step:'end',lineStyle:{type:i?'dashed':'solid'}}))}})
}
d.widgets.push({id:'leaders',kind:'table',title:'Largest SAT queues',datasets:['satLeaders']})
d.layout=[{title:'Level 7',panels:[
 {title:'Progress',columns:4,widgets:['phase','closed','completed','remaining','queued','waiting','avoided','sat','saved']},
 {title:'Deferred SAT',columns:2,widgets:['backlog','leaders']},
 {title:'Coverage',columns:2,widgets:['progress','cells']},
 {title:'Diagnostics',columns:4,widgets:['screened','cuts','deferred','proofs','checked','capacity','gpuorbit','gpubest','gpucurrent','gpuflips']},
 {title:'Residuals',columns:2,widgets:['rankPlot','atlas']},
 {title:'Recent',columns:1,widgets:['parents']}
]}]
fs.writeFileSync('level7/probe.json',JSON.stringify(d,null,2))
