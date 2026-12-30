import fs from 'node:fs'
const d=JSON.parse(fs.readFileSync('adaptive/probe.json'))
d.title='SS4 · Nine projected parents · v10.6'
d.session.title='SS4 · Mixed projection sample'
d.description='Three orbits, each sampled at the minimum, median and maximum number of historical cutoffs among remaining v10.4 pairs. One plan per parent. A model or limit leaves the parent open. Only 16384 exclusions close it. Times include checkpoint IO and omit time spent on other parents. A partial run keeps unfinished branches open.'
d.datasets=[]
d.widgets=[]
const fields={phase:'Phase',finished:'Decided or stopped / 9',closed:'Parents excluded',open:'Stopped without exclusion',ab:'AB visited',cuts:'AB excluded',b:'Additional B images',s:'Elapsed seconds'}
function dataset(id,fields,str=[],mode='snapshot'){d.datasets.push({id,mode,dimensions:Object.entries(fields).map(([id,label])=>str.includes(id)?{id,label,type:'string',domain:'categorical'}:{id,label,type:'integer',domain:'discrete',quantization:1,min:0,max:null})})}
dataset('metrics',fields,['phase'])
dataset('trace',{s:'Seconds',ab:'Visited',cuts:'Excluded',b:'Conditional B'},[],'append')
dataset('matrix',{a:'A image',parent:'Orbit and pivot',n:'B continuations'},['a','parent'])
dataset('detail',{parent:'Orbit and pivot',band:'Stratum',pilot:'Prior limits / 256',phase:'Status',ab:'AB visited',extra:'Need B',sub:'Closed via B',cuts:'Excluded / 16384',b:'B images',ms:'Work (ms)'},['parent','band','phase'])
for(const [id,title] of Object.entries(fields))d.widgets.push({id,kind:'kpi',title,datasets:['metrics'],field:id,reduce:'last'})
d.widgets.push({id:'atlas',title:'Prefixes requiring extra B · per A image · up to 512',kind:'chart',datasets:['matrix'],option:{grid:{bottom:75},xAxis:{type:'category'},yAxis:{type:'category'},visualMap:{dimension:2,min:0,max:512,orient:'horizontal',left:'center',bottom:0},series:[{type:'heatmap',datasetIndex:0,encode:{x:'a',y:'parent',value:'n'},label:{show:false},progressive:0}]}})
d.widgets.push({id:'parents',kind:'table',title:'Parent decisions · one mixed plan per pivot',datasets:['detail']})
for(const [id,title,x,ys,type] of [['coverage','AB coverage','s',{ab:'Visited',cuts:'Excluded'},'line'],['extra','Conditional B work','s',{b:'Images'},'line'],['pressure','AB prefixes needing B','parent',{extra:'Requested',sub:'Closed via B'},'bar'],['work','Active time per parent (ms)','parent',{ms:'Work'},'bar']]){
 d.widgets.push({id,title,kind:'chart',datasets:[type==='bar'?'detail':'trace'],option:{legend:{},xAxis:type==='bar'?{type:'category',axisLabel:{rotate:35,interval:0}}:{type:'value'},yAxis:{type:'value',min:0,minInterval:1},series:Object.entries(ys).map(([y,name])=>({name,type,datasetIndex:0,encode:{x,y},...(type==='line'?{showSymbol:false,step:'end'}:{})}))}})
}
d.layout=[{title:'SS4 · Level 7 · target 20 per pivot',panels:[{title:'Progress',columns:4,widgets:Object.keys(fields)},{title:'Three orbits',columns:1,widgets:['parents','atlas']},{title:'Coverage and cost',columns:2,widgets:['coverage','extra','pressure','work']}]}]
fs.writeFileSync('sample/probe.json',JSON.stringify(d,null,2))
