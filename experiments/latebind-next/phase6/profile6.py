"""Recompute development summaries from public counters. No network, weights or confirmation."""
from pathlib import Path
import csv,itertools,statistics,sys
D=Path(__file__).resolve().parent/'reports'
def read(file):
    with (D/file).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (D/name).open('w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def units():
    return ['G%dC%dP%dI%dO%d'%x for x in itertools.product([1,2],[1,2],[1,2],[61,73],[1,2])]
def profile(add):
    basic=['R0','R100']
    arms=basic+add
    tags=['','b21-','b22-']+[a.lower()+'-' for a in add]
    data={}
    for t in tags:
        for r in read(t+'dev.csv'):
            u,a=r['model'].split('-')
            assert r['arm']==a and a in arms and u in units()
            key=u,a,int(r['step']),r['panel']
            assert key not in data
            data[key]=r
    cohort=units()[:8 if 'Q1' in add else 32]
    required=set(itertools.product(cohort,arms,[128,256,384,512],['fit','rect4','last','reverse']))
    assert required<=set(data)
    if 'Q1' not in add:assert set(data)==required
    out=[];sens=[];diff=[];conditional=[]
    for p,key,den in [('rect4','all','groups'),('last','all','groups'),('reverse','all','groups'),('fit','em','questions')]:
        values={}
        for a in arms:
            rows=[data[u,a,512,p] for u in cohort]
            assert all(int(r[den])==512 for r in rows)
            counts={k:sum(int(r[k]) for r in rows) for k in ['questions','em','groups','all','docs','rank','both','lost','fail_rank','person','endpoint','yesterday','other','special','punctuation','lost_person','lost_endpoint','lost_yesterday','lost_other','lost_special','lost_punctuation']}
            assert sum(counts[k] for k in ['em','person','endpoint','yesterday','other','special','punctuation'])==counts['questions']
            v=[int(r[key]) for r in rows]
            values[a]=v
            mean=statistics.mean
            byorder=[mean([x/5.12 for x,r in zip(v,rows) if int(r['order'])==o]) for o in (1,2)]
            out.append(dict(panel=p,arm=a,units=len(cohort),pct=mean(v)/5.12,worst_order=min(byorder),min_num=min(v),max_num=max(v),zero=v.count(0),**counts))
            if p=='rect4':
                perfect=[x for u,x in zip(cohort,v) if int(data[u,a,512,'fit']['em'])==512]
                conditional.append(dict(arm=a,units=len(v),perfect=len(perfect),minimum=min(perfect,default=''),maximum=max(perfect,default=''),n=512))
            for i,ax in enumerate(['g','corpus','pool','init','order']):
                if i<2 and len(cohort)==8:continue
                blocks={}
                for x,r in zip(v,rows):
                    b=tuple(r[j] for j in ['g','corpus','pool','init','order'] if j!=ax)
                    blocks.setdefault(b,[]).append(x)
                assert all(len(t)==2 for t in blocks.values())
                d=[abs(y-x)/5.12 for x,y in blocks.values()]
                sens.append(dict(panel=p,arm=a,axis=ax,n=len(d),mean_abs=mean(d),max_abs=max(d)))
        for a,b in itertools.combinations(arms,2):
            d=[(y-x)/5.12 for x,y in zip(values[a],values[b])]
            diff.append(dict(panel=p,left=b,right=a,avg=mean(d),median=statistics.median(d),minimum=min(d),maximum=max(d),win=sum(x>0 for x in d),tie=d.count(0),loss=sum(x<0 for x in d)))
    prefix='profile-'+('q' if 'Q1' in add else str(len(arms)))
    for tag,items in [('counts',out),('sensitivity',sens),('contrasts',diff),('perfect',conditional)]:
        save(prefix+'-'+tag+'.csv',items)
    for r in out:print(r['panel'],r['arm'],round(r['pct'],3),round(r['worst_order'],3),r['zero'])
if __name__=='__main__':
    add=sys.argv[1:]
    assert add in [[],['R50'],['R50','R25','R75'],['Q2','Q1']]
    profile(add)
