// Exploratory, after the fixed run. Only public development trajectories are read.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const url=n=>new URL('reports/'+n+'.csv',import.meta.url)
function read(n){
 const [header,...lines]=readFileSync(url(n),'utf8').trim().split(/\r?\n/)
 const fields=header.split(',')
 return lines.map(l=>{
   assert(!l.includes('"'))
   const values=l.split(',')
   assert.equal(values.length,fields.length)
   return Object.fromEntries(fields.map((f,i)=>[f,values[i]]))
 })
}
const mean=x=>x.reduce((s,t)=>s+t,0)/x.length
function corr(x,y){
 if(x.length<3)return ''
 const ctr=v=>{let m=mean(v);return v.map(a=>a-m)}
 const u=ctr(x),v=ctr(y),dot=(a,b)=>a.reduce((s,k,i)=>s+k*b[i],0)
 return dot(u,v)/Math.sqrt(dot(u,u)*dot(v,v))||0
}
const tags=['','b21-','b22-','r25-','r50-','r75-','q1-','q2-']
const join=(t,k)=>t.flatMap(a=>read(a+k))
const key=(m,s)=>m+'/'+s
const geo=new Map(join(tags.slice(0,6),'geometry').map(r=>[key(r.model,r.step),r]))
const curves=join(tags,'curve')
const dev=join(tags,'dev')
const grid=dev.filter(r=>r.panel==='rect4')
assert.equal(grid.length,176*4)
assert.equal(geo.size,160*4)
const run=new Map()
for(const r of grid){
 const m=r.model,t=+r.step,g=geo.get(key(m,t))
 const block=curves.filter(c=>c.model===m&&+c.through<=t&& +c.through>t-128)
 assert.equal(block.length,8)
 const fit=dev.find(z=>z.panel==='fit'&&z.model===m&&z.step===r.step)
 const a={model:m,step:t,rect4:+r.all/5.12,fit:+fit.em/5.12,grad:mean(block.map(c=>+c.gradient)),loss:mean(block.map(c=>+c.loss)),gap:g?+g.joint_margin:'',positive:g?100*g.joint_positive:''}
 if(!run.has(m))run.set(m,[])
 run.get(m).push(a)
}
const out=[],chron=[]
for(const arm of ['R0','R25','R50','R75','R100','Q0','Q1','Q2']){
 const aa=[...run].filter(([m])=>arm==='Q0'?m.startsWith('G1C1')&&m.endsWith('-R0'):m.endsWith('-'+arm)).map(([,x])=>x.sort((a,b)=>a.step-b.step))
 assert.equal(aa.length,arm.startsWith('Q')?8:32)
 for(let j=0;j<4;j++){
  const rows=aa.map(q=>q[j]),end=aa.map(q=>q[3].rect4)
  const now=rows.map(q=>q.rect4),delta=k=>aa.map(q=>q[j][k]-q[j-1][k])
  const vals=k=>rows.map(q=>q[k]),isR=rows[0].gap!==''
  const stats={arm,step:128*(j+1),n:aa.length}
  for(const k of ['fit','rect4','loss','grad','gap','positive']){
    const ok=vals(k).every(v=>v!==''&&Number.isFinite(v))
    stats[k]=ok?mean(vals(k)):''
    stats[k+'_r_final']=ok?corr(vals(k),end):''
  }
  stats.r_gap_change_accuracy_change=j&&isR?corr(delta('gap'),delta('rect4')):''
  stats.r_grad_change_accuracy_change=j?corr(delta('grad'),delta('rect4')):''
  stats.up25=j?delta('rect4').filter(x=>x>=25).length:''
  stats.down25=j?delta('rect4').filter(x=>x<=-25).length:''
  stats.reached=now.filter(x=>x>=90).length
  stats.sustained=aa.filter(q=>q.slice(j).every(x=>x.rect4>=90)).length
  stats.first_sustained=aa.filter(q=>q.findIndex((_,i)=>q.slice(i).every(x=>x.rect4>=90))===j).length
  stats.disappeared=aa.filter(q=>q[j].rect4>=90&&q.slice(j+1).some(x=>x.rect4<90)).length
  out.push(stats)
  if(arm!=='Q0')chron.push(...rows)
 }
}
for(const [n,arr] of [['dynamics',out],['dynamics-units',chron]]){
 const csv=[Object.keys(arr[0]),...arr.map(r=>Object.values(r))].map(row=>row.join(',')).join('\n')+'\n'
 if(process.argv.includes('--write'))writeFileSync(url(n),csv)
 else assert.equal(readFileSync(url(n),'utf8'),csv)
 console.log(n,arr.length)
}
