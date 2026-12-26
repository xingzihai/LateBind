from pathlib import Path
import sys
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../public72/r')
d=pd.read_csv(root/'evaluation_metrics.csv')
b=d.query('mix=="B"')
sv=pd.read_csv('analysis/service.csv').set_index('arm')
seed=pd.read_csv('analysis/seed_influence.csv').query('arm=="C0"')
mpl.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'font.size':12,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
navy='#142D44';muted='#425977';teal='#00756D';gold='#C86131';soft='#E6ECF2';blue='#4573B0'
fig,axs=plt.subplots(2,2,figsize=(15,10),facecolor='white')
fig.subplots_adjust(left=.082,right=.952,top=.808,bottom=.14,hspace=.64,wspace=.27)
fig.text(.048,.939,'LateBind-Core 0.2    /    预测、方向与服务成本',fontsize=24,weight='bold',color=navy)
fig.text(.048,.89,'单卡 V100    ·    约 714 万参数    ·    B 配方    ·    72 个留出仓库    ·    6 个种子 × 2 种组批    ·    服务复测另取 J0 前三个种子',color=muted,fontsize=13)
for ax in axs.ravel():
    ax.set_axisbelow(True);ax.grid(axis='x',color=soft);ax.tick_params(length=0,pad=5,colors=muted,labelsize=11)
def title(ax,s):ax.set_title(s,loc='left',fontweight='bold',fontsize=15,color=navy,pad=13)
a,c,e,f=axs.ravel();arms=['G','T','C0','CR','L']
for ax in [a,c,f]:
    ax.set_ylim(-.54,4.54);ax.set_yticks(range(4,-1,-1),arms)
for i,arm in enumerate(arms):
    t=b[b.arm==arm];y=4-i;cl=teal if arm=='C0' else blue
    m=t.repo_ce.mean()
    a.scatter(t.repo_ce,y+np.linspace(-.17,.17,12),s=21,color=cl,alpha=.43,linewidths=0)
    a.scatter(m,y,marker='|',s=240,color=navy,lw=2)
    a.text(m+.012,y,f'{m:.4f}',va='center',color=navy)
    x=t.direction.sum()/30.72;z=t.identical.sum()/30.72
    c.barh(y,x,color=teal,height=.62);c.barh(y,100-z-x,left=x,color='#DAE3EF',height=.62);c.barh(y,z,left=100-z,color='#8095B1',height=.62)
    c.text(102,y,f'{x:.1f}%',va='center',color=teal)
    v=sv.loc[arm]
    f.barh(y,v.pre,color=gold,height=.59);f.barh(y,v.rest,color='#BFCFE1',left=v.pre,height=.59)
    f.text(v.pre*.5,y,f'{v.pre:.2f}',color='white',ha='center',va='center',fontsize=10)
    f.text(v.sec+.38,y,f'{v.good_s:.1f}/s',color=navy,va='center',fontsize=10)
a.set_xlim(.894,1.125);a.set_xticks([.9,.95,1,1.05,1.1]);a.set_xlabel('每点一个训练终点，竖线为均值',color=muted,fontsize=11)
title(a,'01   仓库等权损失（nat，越低越好）')
title(c,'02   反转条件时，改变输出也可能两边都错')
c.set_xlim(0,117);c.set_xticks([0,25,50,75,100]);c.set_xlabel('从左至右为双向均通过、其余变化、输出相同（%）',fontsize=10,color=muted)
v=seed['diff'].to_numpy();k=np.arange(len(seed))
e.grid(False);e.grid(axis='y',color=soft);e.axhline(0,color=muted,lw=1)
e.bar(k,v,color=[teal if w>0 else gold for w in v],width=.57)
for x,y in enumerate(v): e.text(x,y+(.7 if y>0 else -.85),f'{y:+.2f}',ha='center',va='bottom' if y>0 else 'top',color=navy,fontsize=10)
e.set_xticks(k,seed.seed);e.set_ylim(-36,10);e.set_yticks([-30,-20,-10,0]);e.set_xlabel('按种子平均两种组批，全体均值 −3.74 个百分点',fontsize=10,color=muted)
title(e,'03   C0 双向通过率变化（B 减 A，百分点）')
f.set_xlim(0,26);f.set_xticks([0,5,10,15,20,25]);f.set_xlabel('橙色为预填及补位计时，右侧为平均正确程序数／秒',fontsize=10,color=muted)
title(f,'04   处理 2,048 个请求的平均耗时（秒）')
fig.text(.048,.05,'方向统计按 256 对 × 12 个模型终点汇总，样本有重复。服务负载由 128 道旧题重复 16 次构成，计时不含判分。图中没有独立人工题 pass@1。',fontsize=11,color=muted)
fig.savefig('Core-02-review.png',dpi=150)
