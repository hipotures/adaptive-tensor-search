import fs from 'node:fs'
const d=JSON.parse(fs.readFileSync('sample/probe.json'))
d.title='SS4 · DFS, alternate B and Nodus · v10.7'
d.session.title='SS4 · Resume nine projected parents'
d.description='Resume v10.6. Deep DFS on 26 recorded leaves, then up to two other directions per blocked prefix. Nodus checks the shortest viable list. A prefix requires one complete direction. Additional B and SAT successes can overlap. Models are local. Parent totals include one already closed. Work counters include replayed checkpoints.'
d.datasets=[]
d.widgets=[]
const fields={phase:'Phase',front:'Deep DFS cuts / 26',fixed:'Old prefixes closed / 8',closed:'Parents excluded / 9',gain:'New AB cuts',left:'Still queued',resume:'Fresh prefixes tried',defer:'Deferred prefixes',alt:'Prefixes retried',byalt:'Closed on alternate B',checked:'Logical leaf checks',models:'Projected models',sat:'Nodus leaves',satcut:'Double UNSAT',unknown:'SAT inconclusive',s:'Elapsed seconds'}
function dataset(id,fields,str=[],mode='snapshot'){d.datasets.push({id,mode,dimensions:Object.entries(fields).map(([id,label])=>str.includes(id)?{id,label,type:'string',domain:'categorical'}:{id,label,type:'integer',domain:'discrete',quantization:1,min:0,max:null})})}
dataset('metrics',fields,['phase'])
dataset('trace',{s:'Seconds',gain:'New AB cuts',alt:'Retried',sat:'SAT leaves',unknown:'Inconclusive'},[],'append')
dataset('matrix',{a:'A image',parent:'Orbit and pivot',n:'Unresolved B prefixes'},['a','parent'])
dataset('detail',{parent:'Orbit and pivot',phase:'Status',before:'Prior cuts',cuts:'Excluded / 16384',gain:'New',left:'Queued',solved:'Recovered',alt:'Retried',byalt:'Alt closed',sat:'SAT',unknown:'Unknown',defer:'Deferred'},['parent','phase'])
for(const [id,title] of Object.entries(fields))d.widgets.push({id,kind:'kpi',title,datasets:['metrics'],field:id,reduce:'last'})
d.widgets.push({id:'atlas',title:'Unresolved prefixes by A image · lower is better',kind:'chart',datasets:['matrix'],option:{grid:{bottom:75},xAxis:{type:'category'},yAxis:{type:'category'},visualMap:{dimension:2,min:0,max:512,orient:'horizontal',left:'center',bottom:0},series:[{type:'heatmap',datasetIndex:0,encode:{x:'a',y:'parent',value:'n'},label:{show:false},progressive:0}]}})
d.widgets.push({id:'parents',kind:'table',title:'Coverage by parent · incomplete covers remain open',datasets:['detail']})
for(const [id,title,ys] of [['coverage','AB decisions since v10.6',{gain:'New cuts',alt:'Retry'}],['nodus','Nodus fallback',{sat:'Leaves',unknown:'Inconclusive'}]]){
 d.widgets.push({id,title,kind:'chart',datasets:['trace'],option:{legend:{},xAxis:{type:'value'},yAxis:{type:'value',min:0,minInterval:1},series:Object.entries(ys).map(([y,name])=>({name,type:'line',datasetIndex:0,encode:{x:'s',y},showSymbol:false,step:'end'}))}})
}
d.layout=[{title:'SS4 · Level 7 · target 20 per pivot',panels:[{title:'Recovery and continuation',columns:4,widgets:Object.keys(fields)},{title:'Three orbits',columns:1,widgets:['parents','atlas']},{title:'Decisions',columns:2,widgets:['coverage','nodus']}]}]
fs.writeFileSync('continuation/probe.json',JSON.stringify(d,null,2))
