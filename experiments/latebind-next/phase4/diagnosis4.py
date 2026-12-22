"""Additional summaries of existing records. No candidate selection or new forward passes."""
from analyze4 import *
def report(split):
    ids=CORE+OTHER+COVER+json.loads((REP/'branch.json').read_text())['models']
    data=get(split)
    rows=[];aggregates=[];per_rect=[]
    for n in ids:
        for p in [k for k in panels(n) if k in ['last','length','reverse'] or k in GRID and k.endswith('-0-0-2-plain')]:
            a=fetch(n,split,p)
            ev=events(a)
            d=a[...,4].astype('d')-a[...,5]
            positive=d>0
            wrong=~ev['em']
            bad=ev['dual'][...,None]&wrong
            rec=dict(model=n,panel=p,n=wrong.size,docs=ev['both'].size,em=ev['em'].sum(),both=ev['both'].sum(),
                dual=ev['dual'].sum(),lost=ev['competition'].sum(),positive=positive.sum(),positive_wrong=(positive&wrong).sum(),
                lost_questions=bad.sum(),tie=ev['tie'].sum(),Gtie=ev['Gtie'].sum())
            for q in [5,50,95]:rec['G'+str(q)]=np.percentile(d.mean(-1),q)
            for k in ['special','other_city','length','offset']:
                rec[k]=ev[k].sum();rec['dual_'+k]=ev['dual_'+k].sum()
            loc=[]
            for t,q,y,i,m,s,j,ns,places in view(data,p):
                if not bad[i,m,s,j]:continue
                start,end=map(int,a[i,m,s,j,:2])
                l,r=addr(t,y)
                if start<2:continue
                loc.append((start-l,end-r))
            rec['start_early']=sum(l<0 for l,r in loc)
            rec['end_late']=sum(r>0 for l,r in loc)
            rec['start_exact']=sum(l==0 for l,r in loc)
            rec['end_exact']=sum(r==0 for l,r in loc)
            rows.append(rec)
    for arm in ('D','H'):
        ns=[n for n in CORE if n.split('-')[2]==arm]
        for p in FULL:
            a=[events(fetch(n,split,p)) for n in ns]
            record=dict(arm=arm,panel=p,runs=len(a),questions=sum(r['em'].size for r in a),docs=sum(r['doc'].size for r in a),groups=sum(r['all'].size for r in a))
            for k in ('em','doc','all','rank','person','changed','competition','tie'):
                if k in a[0]:record[k]=sum(r[k].sum() for r in a)
            if p in ('neutral','yesterday'):
                ref=[events(fetch(n,split,'diff'))['em'] for n in ns]
                record['kept']=sum((x['em']&y).sum() for x,y in zip(a,ref))
                record['kept_n']=sum(x.sum() for x in ref)
            aggregates.append(record)
            if 'rect' in p:
                keys=np.array(['+'.join(sorted(rect(names(d,p)[0]))) for d in data])
                for k in sorted(set(keys)):
                    counts=[r['all'][keys==k].sum() for r in a]
                    per_rect.append(dict(arm=arm,panel=p,rectangle=k,groups_per_run=int((keys==k).sum())*2,**dict(zip(ns,counts)),hits=sum(counts),groups=int((keys==k).sum())*2*len(a)))
    table(split+'-errors.csv',rows)
    table(split+'-pooled.csv',aggregates)
    table(split+'-blocks.csv',per_rect)
if __name__=='__main__':report(sys.argv[1])
