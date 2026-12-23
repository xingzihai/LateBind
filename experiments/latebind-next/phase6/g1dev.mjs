// G1 only. The two input tables contain unquoted, comma-free scalar fields.
import {readFileSync,writeFileSync} from 'node:fs';
const analyze=(D,G)=>{
 const select=(a,q)=>a.filter(r=>Object.entries(q).every(([k,v])=>r[k]===v))
 const sum=x=>x.reduce((a,b)=>a+b,0), avg=x=>sum(x)/x.length, sd=x=>Math.sqrt(avg(x.map(v=>(v-avg(x))**2)))
 const corr=(x,y)=>avg(x.map((v,i)=>(v-avg(x))*(y[i]-avg(y))))/sd(x)/sd(y)
 const paired=r=>select(r,{arm:'R0'}).map(x=>[x,r.find(y=>y.model===x.model.slice(0,-1)+'100')])
 const metric=(r,k)=>r.map(z=>z[k]),round=x=>+x.toFixed(4)
 D=select(D,{g:1}); G=select(G,{g:1})
 if(D.length!==512||G.length!==128)throw Error('Expected full G1 development grid')
 let rows=[],geo=[],facts=[],sensitivity=[]
 for(let panel of ['rect4','last','reverse','fit']){
   let d=select(D,{step:512,panel})
   for(let [x,y] of paired(d))rows.push({panel,unit:x.model.split('-')[0],R0:x.all,R100:y.all,denom:x.groups,delta:(y.all-x.all)*100/x.groups})
   for(let fac of ['all','corpus','pool','order','init']){
     for(let value of fac==='all'?[0]:[...new Set(metric(d,fac))].sort()){
       let q=fac==='all'?d:select(d,{[fac]:value})
       for(let arm of ['R0','R100']){
         let a=select(q,{arm}),o={}
         for(let k of ['all','groups','em','questions','both','docs','rank','lost','fail_rank','person','endpoint','yesterday','punctuation','special','other'])o[k]=sum(metric(a,k))
         facts.push({panel,fac,value,arm,...o,zero:select(a,{all:0}).length})
       }
     }
     if(fac==='all')continue
     for(let arm of ['R0','R100']){
       let levels=[...new Set(metric(d,fac))].sort()
       let b=select(d,{arm,[fac]:levels[0]}),delta=b.map(x=>{
         let y=select(d,Object.fromEntries(['arm','pool','corpus','order','init'].filter(k=>k!==fac).map(k=>[k,x[k]]))).find(r=>r[fac]===levels[1])
         return 100*(y.all-x.all)/x.groups
       })
       let abs=delta.map(Math.abs).sort((x,y)=>x-y)
       sensitivity.push({panel,fac,arm,pairs:abs.length,signed:avg(delta),average_abs:avg(abs),median_abs:(abs[3]+abs[4])/2,max_abs:abs[7]})
     }
   }
 }
 for(let step of [128,256,384,512]){
   let g=select(G,{step}),pa=paired(g)
   for(let k of Object.keys(g[0]).slice(9)){
     let rec={step,metric:k}
     for(let a of ['R0','R100']){
       let r=select(g,{arm:a}),m=metric(r,k),y=metric(r,'rect4')
       rec[a]=round(avg(m));rec[a+'_r']=round(corr(m,y))
     }
     rec.delta_r=step===128?'':round(corr(pa.map(([x,y])=>y[k]-x[k]),pa.map(([x,y])=>y.rect4-x.rect4)))
     geo.push(rec)
   }
 }
   const early=[]
  for(const arm of ['R0','R100'])for(const step of [128,256,384,512]){
    const g=select(G,{arm,step}),y=g.map(v=>select(G,{model:v.model,step:512})[0].rect4)
    const r={arm,step,units:g.length}
    for(const k of ['rect4','joint_positive','joint_margin','start_query_same_last','start_q_pr','start_k_pr'])r[k]=round(corr(metric(g,k),y))
    r.drops=g.filter((v,i)=>v.rect4>y[i]).length
    early.push(r)
  }
  return {rows,geo,facts,sensitivity,early}
};
const csv=(a)=>[Object.keys(a[0]),...a.map(x=>Object.values(x))].map(x=>x.join(',')).join('\n')+'\n';
const path=n=>new URL('./reports/'+n+'.csv',import.meta.url);
function read(n){
  const [h,...rows]=readFileSync(path(n),'utf8').trim().split(/\r?\n/).map(s=>s.split(','));
  if(!rows.every(r=>r.length===h.length))throw Error(n);
  return rows.map(r=>Object.fromEntries(h.map((k,i)=>[k,r[i]===''||isNaN(r[i])?r[i]:+r[i]])));
}
const tables=analyze(read('dev'),read('geometry'));
for(const [k,v] of Object.entries(tables)){
  const target=path('g1-'+k);
  if(process.argv.includes('--write'))writeFileSync(target,csv(v));
  else if(readFileSync(target,'utf8')!==csv(v))throw Error(k);
  console.log(k,v.length);
}
