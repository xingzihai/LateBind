// Frozen development records only. Each field in these particular inputs is scalar and unquoted.
import {readFileSync,writeFileSync} from 'node:fs';
const combine=read=>{
 const check=(x,k='data invariant')=>{if(!x)throw Error(k)}
 const readTable=p=>{
   const [h,...rows]=read(p).trim().split(/\r?\n/).map(s=>s.split(','))
   return rows.map(r=>{
     check(r.length===h.length,p)
     return Object.fromEntries(h.map((k,i)=>[k,r[i]===''||isNaN(r[i])?r[i]:+r[i]]))
   })
 }
 const table=p=>['','b21-','b22-'].flatMap(tag=>readTable(tag+p))
 const D=table('dev'),G=table('geometry'),T=table('timing'),C=table('curve')
 const sel=(a,b)=>a.filter(v=>Object.entries(b).every(([k,x])=>v[k]===x))
 const sum=x=>x.reduce((a,b)=>a+b,0),avg=x=>sum(x)/x.length
 const sd=x=>Math.sqrt(avg(x.map(v=>(v-avg(x))**2)))
 const med=x=>{const u=[...x].sort((a,b)=>a-b);return (u[Math.floor((u.length-1)/2)]+u[Math.floor(u.length/2)])/2}
 const corr=(x,y)=>sd(x)*sd(y)>0?avg(x.map((v,i)=>(v-avg(x))*(y[i]-avg(y))))/sd(x)/sd(y):''
 const fmt=x=>Number.isFinite(x)?+x.toFixed(7):x
 const col=(a,k)=>a.map(v=>v[k]),tot=(a,k)=>sum(col(a,k))
 const one=(d,q)=>{const r=sel(d,q);check(r.length===1,JSON.stringify(q));return r[0]}
 const steps=[128,256,384,512],arms=['R0','R100'],panels=['fit','last','rect4','reverse']
 const factors=['pool','corpus','init','g','order']
 const cells=[...new Set(D.map(v=>v.model.split('-')[0]))].sort()
 const units=[],strata=[],matched=[],changes=[],summary=[],timecourse=[],geometry=[],stability=[],cases=[],gate=[]
 const form=(u,a)=>u+'-'+a
 const records=(a,p,s)=>sel(D,{arm:a,panel:p,step:s})
 check(D.length===1024&&G.length===256&&C.length===2048&&T.length===64&&cells.length===32)
 for(const u of cells){
   for(const a of arms){
     const model=form(u,a),m=one(T,{model})
     const c=sel(C,{model})
     check(c.length===32&&c.every((z,i)=>z.through===16*(i+1)&&Number.isFinite(z.loss+z.gradient)))
     for(let i=0;i<8;i++)for(const k of ['loss','gradient','lr_end'])
       check(c[i][k]===one(C,{model:form(u,'R0'),through:16*(i+1)})[k],'prefix')
     const y=[]
     for(const step of steps){
       const g=one(G,{model,step})
       check(g.rect4===one(D,{model,step,panel:'rect4'}).all)
       y.push(g.rect4)
       for(const panel of panels){
         const r=one(D,{model,panel,step})
         check(u===`G${r.g}C${r.corpus}P${r.pool}I${r.init}O${r.order}`&&r.arm===a)
         check(r.groups===(panel==='fit'?128:512)&&r.docs===2*r.groups)
         check(r.questions===r.docs*(panel==='rect4'?4:2))
         check(r.em+r.person+r.endpoint+r.yesterday+r.special+r.punctuation+r.other===r.questions)
         if(step===128){
           const ref=one(D,{model:form(u,'R0'),panel,step})
           for(const k in r)if(!['model','arm','seconds'].includes(k))check(r[k]===ref[k])
         }
       }
     }
     stability.push({model,s128:y[0],s256:y[1],s384:y[2],s512:y[3],
       first_sustained:steps.find((_,i)=>y.slice(i).every(x=>x>=.9*512))||0,
       drop384:y[2]>y[3]?1:0,fit_em:one(D,{model,panel:'fit',step:512}).em})
   }
   for(const panel of panels){
     const [x,y]=arms.map(a=>one(D,{model:form(u,a),panel,step:512}))
     const v={unit:u,panel}
     for(const k of factors)v[k]=x[k]
     units.push({...v,R0:x.all,R100:y.all,n:x.groups,delta:100*(y.all-x.all)/x.groups})
   }
 }
 for(const panel of panels){
   const data=sel(units,{panel})
   for(const factor of ['total',...factors]){
     const levels=factor==='total'?[0]:[...new Set(col(data,factor))].sort()
     for(const level of levels){
       const sub=factor==='total'?data:sel(data,{[factor]:level})
       const d=col(sub,'delta')
       const res={panel,factor,level,pairs:d.length,R0:tot(sub,'R0'),R100:tot(sub,'R100'),n:tot(sub,'n'),
         delta:avg(d),median:med(d),sd:sd(d)*Math.sqrt(d.length/(d.length-1)),lo:Math.min(...d),hi:Math.max(...d),
         win:d.filter(x=>x>0).length,tied:d.filter(x=>!x).length,loss:d.filter(x=>x<0).length,
         zero0:sel(sub,{R0:0}).length,zero100:sel(sub,{R100:0}).length}
       strata.push(res)
     }
     if(factor==='total')continue
     const s=[]
     for(const r of sel(data,{[factor]:levels[0]})){
       const other=one(data,{...Object.fromEntries(factors.map(k=>[k,r[k]])),[factor]:levels[1]})
       const rec={panel,factor,base:r.unit,second:other.unit,
         R0:(other.R0-r.R0)*100/r.n,R100:(other.R100-r.R100)*100/r.n,interaction:other.delta-r.delta}
       s.push(rec);changes.push(rec)
     }
     for(const arm of [...arms,'interaction']){
       const d=col(s,arm),abs=d.map(Math.abs)
       matched.push({panel,factor,arm,pairs:d.length,mean:avg(d),mean_abs:avg(abs),median_abs:med(abs),max_abs:Math.max(...abs)})
     }
   }
   for(const arm of arms)for(const step of steps){
     const sub=records(arm,panel,step),v={panel,arm,step}
     for(const k of ['em','questions','all','groups','rank','docs','both','lost','fail_rank','person','endpoint','yesterday','other','special','punctuation','rank_ties'])v[k]=tot(sub,k)
     v.pct=100*v.all/v.groups
     v.zero=sel(sub,{all:0}).length
     timecourse.push(v)
     if(step===512)summary.push(v)
   }
 }
 for(const step of steps){
   const gg=arms.map(arm=>cells.map(u=>one(G,{model:form(u,arm),step})))
   const diff=k=>gg[1].map((r,i)=>r[k]-gg[0][i][k])
   for(const k of Object.keys(G[0]).slice(9)){
     const r={step,metric:k}
     for(const [i,a] of arms.entries()){
       const x=col(gg[i],k)
       r[a]=avg(x)
       r[a+'_r']=corr(x,col(gg[i],'rect4'))
       r[a+'_to512']=corr(x,gg[i].map(v=>one(G,{model:v.model,step:512}).rect4))
     }
     r.delta_r=corr(diff(k),diff('rect4'))
     geometry.push(r)
   }
 }
 const R=records('R0','rect4',512),F=records('R0','fit',512)
 const fit=[1,2].map(pool=>avg(col(sel(F,{pool}),'em'))/512)
 const orders=[1,2].map(order=>avg(col(sel(R,{order}),'all'))/512)
 const score=avg(orders),bad=tot(R,'groups')-tot(R,'all'),wrong=tot(R,'fail_rank')
 gate.push({fit1:fit[0],fit2:fit[1],O1:orders[0],O2:orders[1],rect4:score,bad,rank_bad:wrong,
   trigger:+(Math.min(...fit)>=.95&&(score<.90||Math.min(...orders)<.80)&&bad>0&&2*wrong>=bad),
   underfit:stability.filter(v=>v.fit_em/512<.8).length})
 for(const a of arms){
   const sub=stability.filter(v=>v.model.endsWith('-'+a))
   const c={arm:a}
   for(const s of [0,...steps])c['first'+s]=sel(sub,{first_sustained:s}).length
   c.drops384=tot(sub,'drop384')
   cases.push(c)
 }
 const cost=[1,2].map(g=>{
   const t=T.filter(v=>v.model.startsWith('G'+g))
   const logical=r=>r.logical??r.seconds
   return {g,n:t.length,update_s:sum(t.map(r=>r.model.endsWith('-R0')?logical(r):(r.after??r.incremental_seconds))),
     eval_s:tot(D.filter(v=>v.g===g&&(v.arm==='R0'||v.step>128)),'seconds'),peak_kib:Math.max(...t.map(r=>r.peak??r.rss_kib)),
     median_positions_s:med(t.map(r=>1638400/logical(r)))}
 })
 const out={units,strata,matched,changes,summary,timecourse,geometry,stability,cases,gate,cost}
 for(const a of Object.values(out))for(const r of a)for(const k in r)r[k]=fmt(r[k])
 return out
};
const csv=a=>[Object.keys(a[0]),...a.map(Object.values)].map(r=>r.join(',')).join('\n')+'\n';
const path=k=>new URL('./reports/'+k+'.csv',import.meta.url);
const src=k=>{
  const s=readFileSync(path(k),'utf8')
  if(k.startsWith('b2'))return s
  const [h,...r]=s.trim().split(/\r?\n/)
  return [h,...r.filter(line=>line.startsWith('G1')&&/-R(0|100),/.test(line))].join('\n')+'\n'
};
for(const [k,t] of Object.entries(combine(src))){
  const p=path('core-'+k)
  if(process.argv.includes('--write'))writeFileSync(p,csv(t))
  else if(readFileSync(p,'utf8')!==csv(t))throw Error(k)
  console.log(k,t.length)
}
