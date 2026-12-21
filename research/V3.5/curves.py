import json,csv,statistics as st,collections
from pathlib import Path as P
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlecolor':'#173452','axes.labelcolor':'#173452','axes.edgecolor':'#a9b9c0','axes.grid':True,'grid.alpha':.16,'axes.axisbelow':True})
P('figures').mkdir(exist_ok=True)
cfg=json.load(open('protocol.json'))
jobs=cfg['order']
records=[];summary=[]
gpu=[json.loads(x) for x in open('received/monitor.jsonl')]
wall={x['job']:x['wall'] for x in map(json.loads,open('received/queue.jsonl')) if x['state']=='verify'}
for j in jobs:
 g=j[0];d=P('received')/g/('seed-27'+j[1:])
 if not (d/'summary.json').exists():continue
 opt=json.load(open(d/'settings.json'));s=json.load(open(d/'summary.json'))
 steps=[]
 for f in sorted(d.glob('steps*.jsonl'),key=lambda p:int(p.stem.split('-')[-1])):
  steps[int(f.stem.split('-')[1]):]=list(map(json.loads,f.open()))
 assert len(steps)==s['steps']
 v=[list(map(float,m['gpu'].split(','))) for m in gpu if m['job']==j and m['step']]
 summary.append(dict(job=j,seed=opt['seed'],arms='/'.join(opt['arms']),device=opt['hardware'],wall_s=wall[j],gpu_busy_pct=st.mean(z[1] for z in v),temperature_max_C=max(z[0] for z in v),gpu_MiB=max(z[2] for z in v),mean_power_W=st.mean(z[3] for z in v),**{k:t for k,t in s.items() if k!='sha256'}))
 for i in range(0,len(steps),200):
  z=steps[i:i+200];b=steps[i-1] if i else dict(seen=0,elapsed_s=0)
  records.append(dict(job=j,step=z[-1]['step'],seen=z[-1]['seen'],lr=z[-1]['lr'],rate=(z[-1]['seen']-b['seen'])/(z[-1]['elapsed_s']-b['elapsed_s']),**{a:st.mean(x[a] for x in z) for a in opt['arms']}))
for name,data in [('training_windows',records),('training_runs',summary)]:
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
colors=['#00786D','#B55328','#3663AC','#89528E']
fig,axes=plt.subplots(2,2,figsize=(12,7.4),layout='constrained')
for g,ax in zip('AFMB',axes.flat):
 arms=['late','transformer','base','noloss'] if g!='B' else ['late','S','R','R0']
 for a,color in zip(arms,colors):
  curves=[]
  for n in range(11,14):
   rows=[r for r in records if r['job']==g+str(n)]
   x=[r['seen']/1e6 for r in rows];y=[r[a] for r in rows];curves.append(y)
  m=np.array(curves)
  ax.fill_between(x,m.min(0),m.max(0),color=color,alpha=.1)
  ax.plot(x,m.mean(0),label=a,color=color,lw=1.6)
 ax.set(title=g+'  ·  '+dict(A='原数据',F='筛选先行',M='运算先行',B='读取与角色消融')[g],yscale='log',xlabel='非填充输入（百万 token）',ylabel='训练目标（对数轴）')
 ax.legend(ncol=2,fontsize=8)
fig.suptitle('V3.5   |   三个预定种子的均值与极差，每 200 步一窗，含辅助损失的曲线不宜直接比高低',fontsize=13)
fig.savefig('figures/loss.png',dpi=160)
fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for j in jobs:
 rows=[r for r in records if r['job']==j]
 for a,k,factor in zip(ax,['lr','rate'],[1000,.001]):
  a.plot([r['seen']/1e6 for r in rows],[r[k]*factor for r in rows],alpha=.52,lw=1,color=colors['AFMB'.index(j[0])],label=j[0] if j.endswith('11') else None)
  a.set_xlabel('每模型非填充输入（百万 token）')
ax[0].set_title('学习率 × 1000')
ax[1].set_title('共同进度（千 token/s）')
ax[1].legend(ncol=4)
fig.savefig('figures/throughput.png',dpi=160)
data=list(csv.DictReader(open('results.csv')))
fig,axes=plt.subplots(1,3,figsize=(12,4.8),layout='constrained')
for g,ax in zip('AFM',axes):
 for i,a in enumerate(['late','base','noloss','transformer']):
  vals=[int(r['ok']) for r in data if r['group']==g and r['arm']==a and r['metric']=='ALL' and r['suite']=='novel34']
  ax.scatter([i-.12,i,i+.12],vals[:3],color=colors[i],s=48)
  ax.scatter([i-.06,i+.06],vals[3:],edgecolors=colors[i],facecolors='none',s=46)
  ax.hlines(st.mean(vals),i-.32,i+.32,color='#193148',lw=2)
 ax.set(title=g,xticks=range(4),ylim=(40,105),ylabel='通过题数 / 128' if g=='A' else '')
 ax.set_xticklabels(['计划','九槽','无监督','T'])
fig.suptitle('陌生题面回归   |   实心为预定三种子，空心为补充种子，横线为五种子均值')
fig.savefig('figures/seeds.png',dpi=160)
