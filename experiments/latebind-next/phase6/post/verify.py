"""Independent arithmetic replay, no model execution. NumPy only."""
import csv,json,sys,os
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'reports'
def read(n):
    with (R/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def eq(a,b):assert abs(float(a)-float(b))<1e-9,(a,b)
def bounds(groups,lo,hi):
    rng=np.random.default_rng(6701)
    stats=np.zeros(10000)
    for pool in [1,2]:
        delta,weight=groups[pool]
        k=len(weight)
        idx=rng.integers(k,size=(10000,k))
        stats+=50*delta[idx].sum(1)/weight[idx].sum(1)
    l,h=np.quantile(stats,[.025,.975])
    eq(l,lo);eq(h,hi)
def verify():
    names=json.loads((R/'freeze.json').read_text())['names']
    assert len(set(names))==176
    x={}
    for r in read('failures'):
        ix=list(map(int,r['failed_mirror_index'].split()))
        assert all(0<=i<512 for i in ix) and len(set(ix))==len(ix)==int(r['n_failed'])
        v=np.ones(512,dtype=int)
        v[ix]=0
        x[r['model'],r['panel']]=v
    assert len(x)==880 and {n for n,p in x}==set(names)
    for r in read('main'):
        eq(r['all'],x[r['model'],r['panel']].sum())
    for r in read('stable'):
        a=r['arm'];p=r['panel']
        y=[n for n in names if n.endswith('-'+a) or (a=='Q0' and n.startswith('G1C1') and n.endswith('-R0'))]
        eq(r['pct'],100*np.mean([x[n,p] for n in y]))
        eq(r['worst_order'],min(100*np.mean([x[n,p] for n in y if n[10]==o]) for o in '12'))
    pairs=read('paired');identity=read('identity');loo=read('sensitivity')
    assert len(pairs)==1240 and len(loo)==len(identity)
    ids=0
    for r in read('summary'):
        p,a=r['panel'],r['contrast']
        left,right=a.split('-')
        sel=[s for s in pairs if (s['panel'],s['contrast'])==(p,a)]
        eq(len(sel),r['pairs'])
        assert len(sel)==(8 if a.startswith('Q') else 32)
        def diff(s):
            n=s['model'];u=n.split('-')[0]
            if a.startswith('Q'):assert u.startswith('G1C1')
            d=x[u+'-'+left,p]-x[u+'-'+right,p]
            eq((d>0).sum(),s['win']);eq((d<0).sum(),s['loss'])
            eq(d.mean()*100,s['delta'])
            return d
        groups={}
        for b in [1,2]:
            z=np.array([diff(s) for s in sel if int(s['pool'])==b])
            groups[b]=(z.reshape(len(z),256,2).sum(axis=(0,2)),np.full(256,2*len(z)))
        eq(r['avg'],sum(50*q.sum()/w.sum() for q,w in groups.values()))
        bounds(groups,r['mother_lo'],r['mother_hi'])
        if p not in ('rect4','last'):continue
        ids+=1
        for b in [1,2]:
            rows=sorted((s for s in identity if (s['panel'],s['contrast'],int(s['pool']))==(p,a,b)),key=lambda s:s['identity'])
            g,w=[np.array([int(s[k]) for s in rows]) for k in ('net','n')]
            assert g.sum()==groups[b][0].sum() and w.sum()==groups[b][1].sum()
            groups[b]=g,w
        bounds(groups,r['identity_lo'],r['identity_hi'])
        for s in loo:
            if (s['panel'],s['contrast'])!=(p,a):continue
            b=int(s['pool'])
            other,ow=groups[3-b]
            g,w=groups[b]
            row,=[t for t in identity if (t['panel'],t['contrast'],t['pool'],t['identity'])==(p,a,s['pool'],s['excluded'])]
            y=g.sum()-int(row['net']);n=w.sum()-int(row['n'])
            eq(s['equal_pool'],50*(y/n+other.sum()/ow.sum()))
            eq(s['remaining_weighted'],100*(y+other.sum())/(n+ow.sum()))
    print('verified',len(names),len(x),len(pairs),len(read('summary')),ids,len(loo))
def logs():
    root=Path(os.environ['LB6_RUN'])
    for r in read('query-audit'):
        n=r['model']
        lines=[s.split() for s in (root/(n+'.log')).read_text().splitlines() if s.startswith(n+' ')]
        h=json.loads((root/n/'curve.json').read_text())
        assert [int(a[1]) for a in lines]==sorted(list(range(16,513,16))+[129])
        assert all(round(h[int(t)-1]['loss'],5)==float(v) for m,t,v,*_ in lines)
        assert len(h)==512 and json.loads((root/n/'done.json').read_text())['restored']==0
    print('verified 16 query logs')
if __name__=='__main__':
    verify()
    if '--logs' in sys.argv:logs()
