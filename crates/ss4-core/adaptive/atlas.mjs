// The renderer enables heatmap labels by default. Keep the 512-column
// grid legible and draw one complete frame even after a dashboard resize.
export function atlas(counts) {
  const names=['Pending','H / rank','Koszul','Centroid','Quotient','AB model','B closed','B pending','Open','B model']
  const pieces=names.flatMap((name,value)=>{
    if (counts && !counts[value]) return []
    const label=counts ? name+' · '+counts[value].toLocaleString('en-US') : name
    return [{label,value}]
  })
  return {id:'atlas',title:'AB · 32 × 512 images · A rows, B columns',kind:'chart',datasets:['matrix'],
    option:{grid:{bottom:78},xAxis:{type:'category',axisLabel:{interval:31}},yAxis:{type:'category',axisLabel:{interval:1}},
      visualMap:{type:'piecewise',dimension:2,orient:'horizontal',left:'center',bottom:0,
        itemGap:12,selectedMode:false,pieces},
      series:[{type:'heatmap',datasetIndex:0,encode:{x:'b',y:'a',value:'s'},
        label:{show:false},emphasis:{label:{show:false}},progressive:0}]}}
}
