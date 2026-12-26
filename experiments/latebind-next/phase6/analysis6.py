"""Descriptive development-only associations and matched factor sensitivity."""
from dev6 import rows,REP,table,np,avg
from collections import defaultdict
def association(x,y):
    if not len(x) or np.std(x)==0 or np.std(y)==0:return ''
    return float(np.corrcoef(x,y)[0,1])
def geometry():
    geom=rows(REP/'closure-geometry.csv')
    def expand(r):
        a={k:float(v) for k,v in r.items() if k not in ('model','arm') and v}
        for l in ['start','end']:
            # Worst (largest) between-person cosine when one character is shared.
            a[l+'_id_gap']=a[l+'_rephrase']-max(a[l+'_query_same_first'],a[l+'_query_same_last'])
        return a
    keys=[k for k in expand(geom[0]) if k not in ['g','pool','order','init','corpus','step']]
    stats=[];paired=[]
    for i in [128,256,384,512]:
        by={r['model']:expand(r) for r in geom if int(r['step'])==i}
        for a in sorted({n.split('-')[1] for n in by}):
            sub=[v for n,v in by.items() if n.endswith('-'+a)]
            for k in keys:
                valid=[v for v in sub if k in v]
                x=[v[k] for v in valid]
                y=[v['rect4'] for v in valid]
                stats.append(dict(step=i,arm=a,metric=k,n=len(x),mean=avg(x) if x else '',r_rect4=association(x,y)))
        if i>128:
            pairs=[(by[n],by[n.replace('-R100','-R0')]) for n in by if n.endswith('-R100')]
            for k in keys:
                dx=[a[k]-b[k] for a,b in pairs if k in a and k in b]
                dy=[a['rect4']-b['rect4'] for a,b in pairs if k in a and k in b]
                paired.append(dict(step=i,metric=k,n=len(dx),mean_delta=avg(dx) if dx else '',r_delta=association(dx,dy)))
    table('geo-mean.csv',stats)
    table('geo-paired.csv',paired)
def matched():
    main=rows(REP/'main.csv')
    variables=['pool','corpus','g','init','order']
    rec=[]
    for p in ['rect4','last','reverse','first','diff']:
        for a in sorted(set(r['arm'] for r in main))+['Q0']:
            sub=[r for r in main if r['panel']==p and (r['arm']==a or (a=='Q0' and r['arm']=='R0' and r['g']==r['corpus']=='1'))]
            for v in variables:
                block=defaultdict(dict)
                for r in sub:block[tuple(r[z] for z in variables if z!=v)][int(r[v])]=int(r['all'])
                vals=[(max(b.items())[1]-min(b.items())[1])/5.12 for b in block.values() if len(b)==2]
                if not vals:continue
                rec.append(dict(panel=p,arm=a,factor=v,pairs=len(vals),signed=avg(vals),mean_abs=avg(np.abs(vals)),
                   median_abs=np.median(np.abs(vals)),max_abs=max(np.abs(vals)),values=' '.join(f'{x:.5f}' for x in vals)))
    table('matched.csv',rec)
if __name__=='__main__':
    geometry()
    matched()
