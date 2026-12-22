import json,csv,statistics as st,collections
from pathlib import Path as P
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlecolor':'#173452','axes.labelcolor':'#173452','axes.edgecolor':'#a9b9c0','axes.grid':True,'grid.alpha':.16,'axes.axisbelow':True})
P('figures').mkdir(exist_ok=True)
cfg=json.load(open('protocol.json'));jobs=cfg['order']
def read(p):return list(csv.DictReader(open(p)))
def table(name,z):
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in z for k in r)));w.writeheader();w.writerows(z)
def figsave(fig,name):
 fig.savefig('figures/'+name+'.png',dpi=155);plt.close(fig)
gpu=[json.loads(x) for x in open('runs/queue.jsonl')]
wins=[];runs=[];details={}
for j in jobs:
 root=P('runs')/j/('seed-27'+j[2:])
 if not (root/'summary.json').exists():continue
 c=json.load(open(root/'settings.json'));s=json.load(open(root/'summary.json'))
 g=np.array([[float(u) for u in t['gpu'].split(',')] for t in gpu if t['task']==j and 'gpu' in t])
 steps=[json.loads(x) for p in sorted(root.glob('steps-*.jsonl')) for x in open(p)]
 assert len(steps)==s['steps']==int((root.parent/'exact').read_text())
 orig=P('repo/research/V3.5/received')/j[1]/root.name
 for a,b in zip(steps,(json.loads(x) for p in sorted(orig.glob('steps-*.jsonl')) for x in open(p)),strict=True):
  for k in ['batch_id','source','nonpad','padded','answers','seen','lr','late','transformer','base','step']:assert a[k]==b[k]
 details[j]=c
 runs.append(dict(job=j,seed=c['seed'],device=c['hardware'],arms=' '.join(c['arms']),params=c['params'],**{k:v for k,v in s.items() if k!='sha256'},samples=len(g),busy_pct=g[:,1].mean(),max_C=g[:,0].max(),max_MiB=g[:,2].max(),max_W=g[:,3].max(),max_ecc=g[:,4].max()))
 prior=t=0
 for i in range(0,len(steps),512):
  z=steps[i:i+512];r=z[-1];m=r['seen'];end=r['elapsed_s']
  wins.append(dict(job=j,step=r['step'],seen=m,seconds=end,lr=r['lr'],tokens_s=(m-prior)/(end-t),**{a:st.mean(x[a] for x in z) for a in c['arms']}))
  prior,t=m,end
table('training',runs);table('windows',wins);json.dump(details,open('architecture_configs.json','w'),indent=2)
C={'base':'#397885','S':'#c37e22','late':'#4055b1','transformer':'#293a46','Taux':'#9976ac','pre9':'#68ae80','pre17':'#c3484e','noloss':'#aa7056'}
fig,ax=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for i,k in enumerate(['SF','PF']):
 for a in C:
  z=[r for r in wins if r['job']==k+'11' and a in r]
  if z:ax[0,i].plot([r['seen']/1e6 for r in z],[r[a] for r in z],label=a,color=C[a])
 ax[0,i].set_title(k+'11  ·  每 512 步平均训练目标');ax[0,i].legend(ncol=3,fontsize=8)
for i,(key,title) in enumerate([('lr','学习率'),('tokens_s','每臂共同进度  ·  token/s')]):
 for j in details:
  z=[r for r in wins if r['job']==j]
  ax[1,i].plot([r['seen']/1e6 for r in z],[r[key] for r in z],color=C['S' if j.startswith('S') else 'pre17'],alpha=.45)
 ax[1,i].set_title(title);ax[1,i].set_xlabel('非填充输入 / 百万')
figsave(fig,'training')
ce=[r for f in sorted(P('ce').glob('*.csv')) for r in read(f)]
table('validation',ce)
data=read('evaluation.csv')
fig,axes=plt.subplots(3,3,figsize=(12,9),layout='constrained')
for i,g in enumerate('AFM'):
 for a in ['late','base','transformer','noloss']:
  for j,(suite,metric) in enumerate([('novel34','ALL'),('panel35','bridge'),('extrapolate','')]):
   source=data if metric else ce
   z=[r for r in source if r['job'].startswith(g) and r['arm']==a and r['suite']==suite and r.get('metric','')==metric]
   x=[20,40,60,80,100]
   y=[st.mean(float(r['pct' if metric else 'nats_per_token']) for r in z if int(r['seen'])//1000000==n) for n in x]
   ax=axes[i,j];ax.plot(x,y,'o-',ms=4,label=a,color=C[a]);ax.set_title(g+'  ·  '+['novel34 / %','bridge / %','数值外推 CE / nat'][j])
   if i==2:ax.set_xlabel('非填充输入 / 百万')
axes[0,0].legend(ncol=2,fontsize=8);figsave(fig,'trajectory')
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
for ax,g in zip(axes,'AFM'):
 for a in C:
  z=[r for r in data if r['group']==g and r['arm']==a and r['metric']=='ALL' and r['suite']=='novel34' and r['M']=='100' and int(r['seed'])<=2713]
  if not z:continue
  counts={r['seed']:int(r['ok']) for r in z}
  ax.scatter(list(counts.values()),[a]*len(counts),color=C[a],alpha=.55)
  ax.scatter([st.mean(counts.values())],[a],color=C[a],marker='|',s=280)
 ax.set_title(g+'  ·  严格通过 / 128');ax.set_xlim(25,130)
figsave(fig,'ablation')
