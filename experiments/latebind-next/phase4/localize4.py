"""Post-hoc classification of the winning span among dual-positive misses."""
from analyze4 import *

def report(split):
    data=get(split)
    rows=[]
    cfg=json.loads((REP/'branch.json').read_text())
    models=CORE[:6]+COVER+cfg['models']
    for n in models:
        for v in VERBS:
            p=f'v-{v}-0-0-2-plain'
            a=fetch(n,split,p)
            ev=events(a)
            bad=ev['dual'][...,None]&~ev['em']
            count=dict.fromkeys(('special','only_first','only_last','covers_gold',
                                 'other_overlap','disjoint'),0)
            margins=[]
            for t,q,y,i,m,s,j,ns,cities in view(data,p):
                if not bad[i,m,s,j]:continue
                pred=a[i,m,s,j]
                left,right=map(int,pred[:2])
                l,r=addr(t,y)
                assert r==l+1 and (left,right)!=(l,r)
                margins.append(float(pred[6])-float(pred[4]))
                if left<2:key='special'
                elif left==right==l:key='only_first'
                elif left==right==r:key='only_last'
                elif left<=l and right>=r:key='covers_gold'
                elif right<l or left>r:key='disjoint'
                else:key='other_overlap'
                count[key]+=1
            assert sum(count.values())==bad.sum() and all(x>=0 for x in margins)
            rows.append(dict(model=n,verb=v,dual=ev['dual'].sum(),lost=ev['competition'].sum(),
                missed=bad.sum(),**count,median_gap=np.median(margins) if margins else ''))
    table(split+'-local.csv',rows)
if __name__=='__main__':report(sys.argv[1])
