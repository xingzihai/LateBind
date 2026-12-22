import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
import numpy as np
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
def label(ax,title):
    ax.set_title(title,fontproperties=font,fontsize=15,loc='left',pad=16,color='#152a47')
    ax.grid(axis='y',color='#e6ecf1')
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,labelcolor='#40536b')
def rows(file):return list(csv.DictReader(open(file+'.csv')))
fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
a,b=axes
cols=['#3167a0','#0a8778','#ba6a26']
for i,(name,k) in enumerate([('Standard','transformer'),('Taux','Taux'),('Shuffled','shuffle')]):
    z=[int(r['ok'])/1.28 for r in rows('novel') if r['phase']=='P1' and r['arm']==k and r['at']=='100']
    a.plot(range(3),z,'o-',label=name,color=cols[i],lw=2.2,ms=7)
a.axhline(305/3.84,ls='--',c='#526175',lw=1)
a.text(0,80.8,'V3.6 Taux   79.4%',fontsize=10,color='#526175')
a.set(xticks=range(3),xticklabels=['3711','3712','3713'],ylim=(45,94),yticks=range(50,91,10))
a.legend(ncol=3,loc='lower center',frameon=False)
label(a,'M 组逐种子通过率（%）')
for i,k in enumerate(['TD','TV','LD','LV']):
    z=[next(int(r['both'])/int(r['pairs'])*100 for r in rows('by_panel') if r['arm']==k and r['panel']==p) for p in ['near','combo','family']]
    loc=np.arange(3)+(i-1.5)*.2
    b.bar(loc,z,width=.18,label=k,color=['#34578b','#83b1e2','#137969','#68b9a3'][i])
    b.text(loc[-1],z[-1]+2,f'{z[-1]:.1f}',ha='center',fontsize=9)
b.set_xticks(range(3),['近迁移','跨组合','新模板族'],fontproperties=font)
b.set(ylim=(0,119),yticks=range(0,101,20))
b.legend(ncol=4,loc='upper center',frameon=False)
label(b,'确认集双向同过率（%）')
fig.savefig('evidence.png',dpi=150)
