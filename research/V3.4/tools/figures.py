"""Regenerate static research figures from the public CSV files. Requires matplotlib and Noto Sans CJK."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import csv,statistics as st
from collections import defaultdict
D=Path(__file__).resolve().parents[1]
def read(file):
    with open(D/'metrics'/(file+'.csv')) as f:yield from csv.DictReader(f)
mpl.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':'#314654','axes.edgecolor':'#93A4AE','xtick.color':'#3C5460','ytick.color':'#3C5460','font.size':10,
    'axes.titleweight':650,'axes.titlecolor':'#16374A','axes.titlepad':10,'axes.unicode_minus':False,'svg.fonttype':'path'})
names=['LateBind','Transformer']
colors=['#006F75','#B94B19']
def plot(ax,x,y,i,points=False):
    ax.plot(x,y,color=colors[i],ls=['-','--'][i],lw=1.7,marker=['o','s'][i] if points else None,
            markersize=4,label=names[i])
def finish(fig,axes,name):
    for ax in axes.flat:
        ax.grid(axis='y',lw=.6,color='#dfe6e9')
        ax.set_axisbelow(True)
    fig.savefig(D/'figures'/(name+'.png'),dpi=175,facecolor='white',bbox_inches='tight')
    plt.close(fig)
keys=['V2','V30','V31','V32','V33','V34']
xlabels=['V2 · S4000','V3.0 · FP32','V3.1 · FP32','V3.2 · AMP','V3.3 · AMP','V3.4 · AMP + 计划监督']
series=defaultdict(list)
for x in read('training_metrics'):
    if x['experiment'] in keys:series[x['experiment']].append(tuple(float(x[k]) for k in ('seen','late','transformer','lr','elapsed_s')))
def batches(key):
    values=series[key]
    width=40 if len(values)<5000 else 200
    result=[]
    prev=elapsed=0
    for j in range(0,len(values),width):
        group=values[j:j+width]
        n,_,_,lr,t=group[-1]
        result.append((n/1e6,st.mean(v[1] for v in group),st.mean(v[2] for v in group),lr*1000,(n-prev)/(t-elapsed)/1000))
        prev,elapsed=n,t
    return list(zip(*result))
fig,axes=plt.subplots(2,3,figsize=(13,6.5),layout='constrained')
for ix,(k,ax) in enumerate(zip(keys,axes.flat)):
    x,l,t,lr,ts=batches(k)
    plot(ax,x,l,0);plot(ax,x,t,1)
    ax.set_yscale('log')
    ax.set_title(xlabels[ix],loc='left')
    ax.set(xlabel='每模型输入 / 百万 token',ylabel='记录目标 · 步均值')
    if ix==0:ax.legend(frameon=False)
fig.suptitle('训练目标随输入量变化     /     V3.4 仅 LateBind 含辅助损失',size=15,weight='bold',color='#173D51')
finish(fig,axes,'train')
fig,axes=plt.subplots(2,3,figsize=(13,6.5),layout='constrained')
for ix,(k,ax) in enumerate(zip(keys,axes.flat)):
    x,l,t,lr,ts=batches(k)
    ax.plot(x,ts,color='#126787',lw=1.6)
    ax.set_ylim(bottom=0)
    ax.set_title(xlabels[ix],loc='left')
    ax.set(xlabel='每模型输入 / 百万 token',ylabel='千输入 token/s')
    right=ax.twinx()
    right.plot(x,lr,color='#994781',ls='--',lw=1.3)
    right.set_ylim(0,.72)
    right.tick_params(axis='y',colors='#994781')
fig.suptitle('双模型训练进度（蓝线，左轴）和学习率 × 1,000（紫虚线，右轴）',size=15,weight='bold',color='#173D51')
finish(fig,axes,'throughput')
fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
validation=list(read('validation'))
for ax,k,g,label in zip(axes,keys[:3],['dev78','composition','composition'],['V2 · 78 道开发题','V3.0 · 组合题','V3.1 · 组合题']):
    data=[r for r in validation if r['experiment']==k and r['suite']==g]
    for i,m in enumerate(('late','transformer')):
        plot(ax,[float(r['seen'])/1e6 for r in data],[float(r[m]) for r in data],i,True)
    ax.set_yscale('log')
    ax.set_title(label,loc='left')
    ax.set(xlabel='每模型输入 / 百万 token',ylabel='答案交叉熵')
axes[0].legend(frameon=False)
finish(fig,axes,'validation')
fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
ev=list(read('evaluation_metrics'))
for ax,k,g,sub,label in zip(axes,keys[3:],['dev32','new33','novel34'],['rewrite','ALL','ALL'],['V3.2 · R1 改写','V3.3 · 三种新改写','V3.4 · 四种新改写']):
    for i,m in enumerate(('late','transformer')):
        data=sorted([(float(r['checkpoint_tokens'])/1e6,float(r['pass_pct'])) for r in ev if r['experiment']==k and r['mode'] in ('snapshot','endpoint') and r['suite']==g and r['group']==sub and r['model']==m])
        assert len(data)==10
        plot(ax,*zip(*data),i,True)
    ax.set_title(label,loc='left')
    ax.set(xlabel='每模型输入 / 百万 token',ylabel='整题通过率 %',ylim=(-3,103))
axes[0].legend(frameon=False)
finish(fig,axes,'snapshots')
fig,axes=plt.subplots(1,3,figsize=(13,3.9),layout='constrained')
bench=list(read('inference_benchmarks'))
for ax,tag,a,b,label in zip(axes,['fixed_main','length','length'],['batch','prompt_tokens','prompt_tokens'],['decode_tokens_s','cache_KiB','extra_MiB'],['26 + 48 · 总解码 token/s','单路 · 逻辑缓存 KiB','单路 · 增量分配峰值 MiB']):
    for i,m in enumerate(('late','transformer')):
        v=sorted((int(r[a]),float(r[b])) for r in bench if r['experiment']=='V34' and r['model']==m and r['test']==tag)
        x,y=zip(*v)
        plot(ax,range(len(v)),y,i,True)
        ax.set_xticks(range(len(v)),[f'{z:,}' for z in x])
    ax.set_title(label,loc='left')
    ax.set_xlabel('并发数' if a=='batch' else '提示长度 / token')
    if b=='cache_KiB':ax.set_yscale('log')
    else:ax.set_ylim(bottom=0)
axes[0].legend(frameon=False)
fig.suptitle('V3.4 · V100     /     缓存与瞬时显存属于不同指标',size=15,weight='bold',color='#173D51')
finish(fig,axes,'inference')
