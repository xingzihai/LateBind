"""Compute descriptive statistics and paired resampling from immutable private records."""
from score4 import *
from collections import defaultdict
def table(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (REP/name).open('w') as f:
        w=csv.DictWriter(f,keys,lineterminator='\n')
        w.writeheader();w.writerows(rows)
def train_summary(ns,label):
    runs=[];trace=[]
    for n in ns:
        d=OUT/n
        info=json.loads((d/'done.json').read_text())
        assert digest(d/'model.npz')==info['sha']
        meta=info['meta']
        r=dict(model=n,**{k:v for k,v in info.items() if k not in ['meta','by']},**info['by'],**{k:meta[k] for k in ['initial','batch','input']},rate=round(info['inputs']/info['seconds'],3))
        runs.append(r)
        trace.extend(dict(model=n,**x) for x in json.loads((d/'curve.json').read_text()))
    table(label+'-fit.csv',runs)
    table(label+'-trace.csv',trace)
def ci(arr,groups=None):
    a=np.asarray(arr,dtype=float)
    rng=np.random.default_rng(44113)
    if groups is None:groups=np.arange(len(a))
    g=np.unique(groups,return_inverse=True)[1]
    c=np.bincount(g)
    sums=np.zeros((len(c),a.shape[1]))
    np.add.at(sums,g,a)
    weights=rng.multinomial(len(c),np.repeat(1/len(c),len(c)),5000)
    rep=(weights@sums)/(weights@c)[:,None]
    return a.mean(0),*np.quantile(rep,[.025,.975],axis=0)
def matched(split,ns,mode):
    data=get(split)
    allpairs=['+'.join(sorted(names(d,'last'))) for d in data]
    firstpairs=['+'.join(sorted(names(d,'first'))) for d in data]
    diffpairs=['+'.join(sorted(names(d,'diff'))) for d in data]
    a={};details=[]
    for n in ns:
        m,_,arm,s,o=n.split('-')[:5]
        if m!=mode or arm not in ['D','H'] or n.endswith('tiny'):continue
        for p in MAIN:
            ev=events(fetch(n,split,p))
            for k in ('four','dual','both','em'):
                z=ev[k].reshape(len(data),-1).mean(1)
                a[(s,o,arm,p,k)]=z
            for pair in sorted(set(allpairs)):
                if p=='last':
                    mask=np.array(allpairs)==pair
                    details.append(dict(model=n,pair=pair,clusters=int(mask.sum()),four=int(ev['four'][mask].sum()),groups=int(mask.sum())*2,dual=int(ev['dual'][mask].sum()),docs=int(mask.sum())*4))
    results=[]
    orders=sorted({k[1] for k in a})
    for order in orders+['all']:
        for seed in [str(s) for s in SEED]+['all']:
            if order=='all' and seed!='all':continue
            def mean(arm,p,k):
                block=[v for (s,o,b,q,h),v in a.items() if (order=='all' or o==order) and (seed=='all' or s==seed) and arm==b and q==p and h==k]
                assert len(block)==(3 if seed=='all' else 1)*(len(orders) if order=='all' else 1)
                return np.mean(block,axis=0)
            fields={}
            for k in ['four','dual','both','em']:
                for p in MAIN:
                    u,v=mean('D',p,k),mean('H',p,k)
                    fields.update({f'D_{p}_{k}':u,f'H_{p}_{k}':v,f'gain_{p}_{k}':v-u})
                fields['delta_'+k]=fields['gain_last_'+k]-fields['gain_diff_'+k]
            for unit,grouping in [('story',None),('lastpair',allpairs),('firstpair',firstpairs),('diffpair',diffpairs)]:
                x,lo,hi=ci(np.stack(list(fields.values()),axis=1),grouping)
                for j,key0 in enumerate(fields):
                    if unit in ['firstpair','diffpair'] and ('_'+unit[:-4]+'_') not in key0:continue
                    results.append(dict(mode=mode,order=order,seed=seed,unit=unit,units=len(set(grouping)) if grouping else len(data),metric=key0,estimate=x[j],lo=lo[j],hi=hi[j]))
    table(f'{split}-{mode}-paired.csv',results)
    table(f'{split}-{mode}-names.csv',details)
    return results
def panel_results(split,ns):
    data=get(split)
    main=[];rects=[];grid=[];cost=[]
    for n in ns:
        idx=json.loads((OUT/n/split/'index.json').read_text())
        assert set(idx)==set(panels(n))
        base=events(fetch(n,split,'diff'))['em']
        cost.append(dict(model=n,seconds=sum(x['seconds'] for x in idx.values()),peak=max(x['peak'] for x in idx.values()),panels=len(idx),computed=sum(not x['alias'] for x in idx.values())))
        for p in panels(n):
            a=fetch(n,split,p)
            e=events(a)
            rec=dict(model=n,panel=p,stories=len(a),questions=e['em'].size,docs=e['doc'].size,groups=e['all'].size)
            if p in ('neutral','yesterday'):
                rec['kept']=(base&e['em']).sum()
                rec['kept_n']=base.sum()
            if p in GRID:
                grid.append(dict(**rec,**{k:e[k].sum() for k in ('em','four','dual','both','competition','pos_length','pos_offset','pos_special','pos_other_city')}))
                continue
            rec.update({k:v.sum() for k,v in e.items()})
            if size(p)==2:
                g=(a[...,4].astype('d')-a[...,5]).mean(-1)
                for q in [0,5,25,50,75,95,100]:rec[f'G{q}']=np.percentile(g,q)
            main.append(rec)
            if 'rect' in p:
                ids=np.array(['+'.join(sorted(rect(names(d,p)[0]))) for d in data])
                assert len(set(ids))==(8 if p.startswith('seen') else 4)
                for r in sorted(set(ids)):
                    z=ids==r
                    rects.append(dict(model=n,panel=p,rect=r,clusters=z.sum(),em=e['em'][z].sum(),n=e['em'][z].size,doc=e['doc'][z].sum(),docs=e['doc'][z].size,all=e['all'][z].sum(),groups=e['all'][z].size))
    for k,v in [('main',main),('rect',rects),('grid',grid),('cost',cost)]:
        if v:table(f'{split}-{k}.csv',v)
def val(n,p,metric='em',split='dev'):
    return events(fetch(n,split,p))[metric].mean()
def avg(ns,p,k='em',split='dev'):
    return float(np.mean([val(n,p,k,split) for n in ns]))
def underfit(ns):
    selected={}
    for n in ns:
        r=json.loads((OUT/n/'done.json').read_text())
        if r['fit']/r['fit_n']<.8:selected.setdefault(tuple(n.split('-')[:3]),n+'-tiny')
    return list(selected.values())
def choose():
    hs=[n for n in CORE if '-H-' in n]
    focus=[n for n in hs if n.endswith('331')]
    details={v:{k:avg(focus,'v-'+v+'-0-0-2-plain',k) for k in ['dual','both','em']} for v in VERBS}
    diff=max(details[x][k]-details[y][k] for x,y in [('在','去了'),('在','居'),('去','赴')] for k in ['dual','em'])
    r=dict(primary=details,coverage=bool(diff>=.10),largest=diff,underfit=underfit(CORE),
           last_dual=avg(hs,'last','dual'),last_both=avg(hs,'last','both'),fit=np.mean([json.loads((OUT/n/'done.json').read_text())['fit']/512 for n in hs]))
    write(REP/'route.json',r)
    print(r)
def branch():
    r=json.loads((REP/'route.json').read_text())
    y=[n for n in COVER if '-Y-' in n]
    u=r['last_dual']
    arm=None
    if r['coverage']:
        p='v-去了-0-0-2-plain'
        r['Y']={k:avg(y,p,k) for k in ('em','both','dual')}
        if r['Y']['dual']-r['Y']['both']>=.15:arm='Y'
    if u>=.70 and u-r['last_both']>=.15:arm='H'
    if arm:head='gate'
    elif r['fit']>=.80 and u<.70:head='query';arm='H'
    else:head='none'
    r.update(arm=arm,head=head,models=[x+'-'+head for x in group('read',arm)] if arm else [])
    write(REP/'branch.json',r)
    print(r)
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='choose':choose()
    elif stage=='branch':branch()
    elif stage=='train':train_summary(sys.argv[3:],sys.argv[2])
    else:
        ns=list(json.loads((REP/'freeze.json').read_text())['models'])
        panel_results(stage,ns)
        for m in ['read','multi','attention']:matched(stage,ns,m)
