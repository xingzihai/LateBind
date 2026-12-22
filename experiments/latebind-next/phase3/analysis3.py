"""Story-cluster inference. Replicates and all mirrored rewrites stay together."""
from score3 import *
from p3data import PANELS
from simple3 import baseline
import csv,itertools
from collections import defaultdict
GROUP_KEYS=['four','both','dual','retained','em','person','changed','tie','G_tie','bias_cancelled','competition','score_change_same','positive','special','opponent','boundary','other','positive_special','positive_opponent','positive_boundary','positive_other','neutral_keep','yesterday_keep','stable_all','all_three','all_six']
def fraction(pair):
    a,b=pair
    return a/b if b else None
def matrix(split,names):
    return {n:json.loads((OUT/n/split/'metrics.json').read_text())['panels'] for n in names}
def panel_csv(split,names):
    data=matrix(split,names)
    counts_keys=[k+t for k in GROUP_KEYS for t in ('_hit','_n')]
    keys=['model','panel','questions','seconds','peak_kib','p00','p05','p25','p50','p75','p95','p100',*counts_keys]
    with (REP/f'{split}.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(keys)
        for n in names:
            peak=json.loads((OUT/n/split/'metrics.json').read_text())['peak_kib']
            for p,v in data[n].items():
                w.writerow([n,p,v['n'],round(v['seconds'],5),peak,*v['G_quantiles'],
                   *[s for k in GROUP_KEYS for s in v['counts'].get(k,('',''))]])
    rule=json.loads((OUT/'rules'/split/'metrics.json').read_text())
    with (REP/f'{split}-rules.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['method','panel',*counts_keys])
        for n,panels in rule.items():
            for p,v in panels.items():w.writerow([n,p,*[s for k in GROUP_KEYS for s in v.get(k,('',''))]])

def group(n):
    if n.endswith('-joint'):return 'joint-'+group(n[:-6])
    items=n.split('-')
    return '-'.join(items[:-2]+[items[-1]])
def by_model(names):
    groups=defaultdict(list)
    for name in names:groups[group(name)].append(name)
    for names1 in groups.values():
        names1.sort(key=lambda n:int(n.split('-')[3]))
        assert [int(n.split('-')[3]) for n in names1]==SEED
    return groups
def totals(split,names):
    results=matrix(split,names)
    d={}
    for tag,models in by_model(names).items():
        d[tag]={}
        for p in results[models[0]]:
            keys=results[models[0]][p]['counts']
            counts_m={k:[results[n][p]['counts'][k] for n in models] for k in keys}
            d[tag][p]={k:dict(seeds=[fraction(z) for z in pairs],pooled=fraction(np.sum(pairs,axis=0)),
              macro=float(np.mean([fraction(z) for z in pairs])) if all(r[1] for r in pairs) else None) for k,pairs in counts_m.items()}
    write(OUT/f'{split}-totals.json',d)
    return d
def get_arrays(n,s,p):
    return shape(unpack(OUT/n/s/(p+'.npz')),p)
def cluster_matrix(n,s):
    a=get_arrays(n,s,'novel')
    v,g=arrays(a)
    fields=['four','both','dual','changed','em','person']
    return np.stack([v[k].reshape(len(a),-1).mean(1) for k in fields],axis=1)
def contrasts(groups):
    for m in CORE:
        for k in (331,907):
            yield (f'{m}-B-{k}',f'{m}-A-{k}')
        for a in 'AB':yield f'{m}-{a}-907',f'{m}-{a}-331'
    for m in ['read','multi','attention']:
        yield f'{m}-mean-B-331',f'{m}-next-B-331'
    for t in ['mean','next']:
        for a,b in itertools.combinations(['read','multi','attention'],2):yield f'{a}-{t}-B-331',f'{b}-{t}-B-331'
    if 'read-mean-C-331' in groups:
        yield 'read-mean-B-331','read-mean-C-331'
        yield 'read-mean-C-331','read-mean-A-331'
    for g in groups:
        if g.startswith('joint-'):yield g,g.removeprefix('joint-')
        if g.startswith('role-'):
            yield g,g.removeprefix('role-')
            yield g,'plain-'+g.removeprefix('role-')
            yield g,'scramble-'+g.removeprefix('role-')
def intervals(s,names):
    gs=by_model(names)
    x={k:np.stack([cluster_matrix(n,s) for n in ns]) for k,ns in gs.items()}
    rng=np.random.default_rng(39711)
    # Counts of appearances are shared by all comparisons and all seeds.
    weights=rng.multinomial(256,np.full(256,1/256),5000)/256.
    with (REP/f'{s}-paired.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['left','right','seed','metric','difference','lo95','hi95','win_clusters','loss_clusters','ties'])
        for a,b in contrasts(gs):
            if a not in x or b not in x:continue
            delta=x[a]-x[b]
            for seed,d in zip(SEED+['macro'],list(delta)+[delta.mean(0)]):
                ci=np.quantile(weights@d,[.025,.975],axis=0)
                for k,name in enumerate(['four','both','dual','changed','em','person']):
                    z=d[:,k]
                    w.writerow([a,b,seed,name,*[round(v,8) for v in (z.mean(),*ci[:,k])],sum(z>0),sum(z<0),sum(z==0)])

def subgroups(split,names):
    data=get(split)
    with (REP/f'{split}-forms.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['model','panel','partition','level','clusters','four','both','dual','em','changed'])
        for n in names:
            for p,field in [('novel','form'),('novel','gap'),('shared','character')]:
                if p=='shared' and n.endswith('907'): continue
                mask=np.array([r[field] if field!='character' else int(r['people'][0][0]==r['shared'][0]) for r in data])
                a=get_arrays(n,split,p)
                for val in np.unique(mask):
                    vec,_=arrays(a[mask==val])
                    w.writerow([n,p,field,val,int((mask==val).sum()),*[int(vec[k].sum()) for k in ['four','both','dual','em','changed']]])

def select():
    d=totals('dev',MAIN+PLUS)
    short={}
    for m in CORE+EXTRA:
        t=d[m+'-B-331']['novel']
        short[m]={k:t[k]['macro'] for k in ['four','both','dual','retained','changed']}
    delta=np.array(d['read-mean-B-331']['novel']['four']['seeds'])-np.array(d['read-mean-A-331']['novel']['four']['seeds'])
    use_c=bool((delta>0).all() and delta.mean()>=.1)
    match=[m for m,t in short.items() if t['dual']>=.70 and t['dual']-t['both']>=.15]
    retain=[m for m,t in short.items() if min(d[m+'-B-331']['novel']['four']['seeds'])>=.70 and min(t['changed'],t['retained'] or 0)>=.80]
    branch='competition' if match else 'retention' if retain else 'binding'
    write(REP/'decision.json',dict(c=use_c,deltas=delta.tolist(),means=short,competition=match,retention=retain,branch=branch))
    print(branch,match,use_c,short)
def run(split,names):
    panel_csv(split,names)
    totals(split,names)
    intervals(split,names)
    subgroups(split,names)

if __name__=='__main__':
    if sys.argv[1]=='select':select()
    else:run(sys.argv[1],json.loads((REP/'freeze.json').read_text())['models'])
