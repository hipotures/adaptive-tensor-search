import {atlas} from './atlas.mjs'
import fs from 'node:fs'
const prior=JSON.parse(fs.readFileSync("hybrid/definition.json"))
const d={protocol_version:1,version:1,experiment_id:'EXPID',session:{...prior.session,title:'SS4 · Adaptive reduction tree'},run:{cadence_s:10,budget_s:600},title:'SS4 · Adaptive reduction tree · v10.5',description:'F₂ · orbit 0123467 · pivot 3266. AB has 16384 images at target 18. Additional B applies only to unresolved images at target 17. Finishing an image does not imply exclusion. A child model cannot establish the rank of the parent. Calibration uses 951 v10.4 cases. Unique checks include calibration. Saved B images are final only. H lower bounds are censored as soon as the filter cannot exclude.',datasets:[],widgets:[],layout:[]}
const fields={phase:'Phase',finished:'Finished AB paths',closed:'Excluded AB paths',ab:'AB visited',b:'B images',limit:'AB node cap',late:'Extra calibration cuts',unique:'Unique checks',hits:'Cache hits',saved:'Final B images saved',eta:'Remaining estimate',time:'Elapsed seconds'}
function dataset(id,fields,str=[],mode='snapshot'){d.datasets.push({id,mode,dimensions:Object.entries(fields).map(([id,label])=>str.includes(id)?{id,label,type:'string',domain:'categorical'}:{id,label,type:'integer',domain:'discrete',quantization:1,min:0,max:null})})}
dataset('metrics',fields,['phase','eta'])
dataset('trace',{s:'Seconds',done:'Finished',closed:'Excluded',ab:'AB visited'},[],'append')
dataset('matrix',{b:'B image',a:'A image',s:'State'},['b','a'])
dataset('hist',{bucket:'dim H',exact:'Exact',lower:'At least'},['bucket'])
dataset('dfs',{phase:'Stage',band:'Nodes',jobs:'Checks',cuts:'Excluded',ms:'Quotient worker time (ms)'},['phase','band'])
for(const id of ['filters','times'])dataset(id,{filter:'Filter',ab:'AB',child:'Conditional B'},['filter'])
for(const id of ['links','waiting','solved','models'])dataset(id,{k:'Position',depth:'Depth',name:'Branch'},['name'])
for(const [id,title] of Object.entries(fields))d.widgets.push({id,kind:'kpi',title,datasets:['metrics'],field:id,reduce:'last'})
function plot(id,title,x,ys,type='bar'){
d.widgets.push({id:id+'Plot',title,kind:'chart',datasets:[id],option:{legend:{},xAxis:{type:type==='bar'?'category':'value'},yAxis:{type:'value',min:0,minInterval:1},series:Object.entries(ys).map(([y,name])=>({name,type,datasetIndex:0,encode:{x,y},...(type==='line'?{showSymbol:false,step:'end'}:{})}))}})
}
plot('trace','Full coverage · 16384 required','s',{ab:'Visited',done:'Finished',closed:'Excluded'},'line')
plot('hist','Dimension of H · main search','bucket',{exact:'Exact',lower:'At least'})
plot('filters','Decisions by filter · logical images','filter',{ab:'AB',child:'Conditional B'})
plot('times','Worker time by method (ms)','filter',{ab:'AB',child:'Conditional B'})
let tree=prior.widgets.find(w=>w.id==='tree')
tree.title='Last five AB prefixes · aggregated B outcomes'
tree.datasets=['links','waiting','solved','models']
tree.option.xAxis={type:'value',min:0,max:100,show:false}
tree.option.series.pop()
tree.option.series.forEach((v,i)=>v.name=['Edges','Root or unresolved','Excluded','Model'][i])
d.widgets.push(tree,{id:'work',kind:'table',title:'Quotient DFS · unique checks only',datasets:['dfs']})
d.widgets.push(atlas())
d.layout=[{title:'0123467 · 3266 · target 20',panels:[{title:'Progress',columns:4,widgets:Object.keys(fields)},{title:'AB projections',columns:1,widgets:['atlas']},{title:'Adaptive frontier',columns:1,widgets:['tree']},{title:'Progress and diagnostics',columns:2,widgets:['tracePlot','histPlot','filtersPlot','timesPlot']},{title:'Calibration and DFS budgets',columns:1,widgets:['work']}]}]
fs.writeFileSync("adaptive/probe.json",JSON.stringify(d,null,2))
