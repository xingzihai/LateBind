"""Regenerate all paired statistics without running any completions."""
import csv,statistics as st,random
from collections import Counter,defaultdict
import numpy as np
from common import *
def table(name,records):
    if not records:return
    keys=list(dict.fromkeys(k for r in records for k in r))
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        w.writeheader()
        w.writerows(records)
def group(xs,n):
    assert len(xs)%n==0
    return [xs[i:i+n] for i in range(0,len(xs),n)]
def summary(ans):
    return dict(n=len(ans),ok=sum(x['ok'] for x in ans),parsed=sum(x['parsed'] for x in ans),
                eos=sum(x['eos'] for x in ans),cap=sum(not x['eos'] for x in ans))
def scope(ans):
    pairs=group(ans,2)
    renamed=[(x[i],x[i+2]) for x in group(ans,4) for i in (0,1)]
    result=dict(**summary(ans),source=sum(x['ok'] for x in ans[::2]),transformed=sum(x['ok'] for x in ans[1::2]),
                pairs=len(pairs),both=sum(x['ok'] and y['ok'] for x,y in pairs),
                eight=sum(all(x['ok'] for x in g) for g in group(ans,8)),mothers=len(ans)//8,
                changed=sum(x['tokens']!=y['tokens'] for x,y in pairs),
                renamed_same=sum(x['tokens']==y['tokens'] for x,y in renamed),
                renamed_pass=sum(x['ok'] and y['ok'] for x,y in renamed),
                positive_margin=sum(x['margin']>0 for x in ans),
                margin=st.mean(x['margin'] for x in ans),
                first_top=sum(x['top']==x['symbols'][0] for x in ans),
                prefer_correct=sum(x['ll'][0]>x['ll'][1] for x in ans),
                both_signals_but_fail=sum(x['ll'][0]>x['ll'][1] and x['margin']>0 and not x['ok'] for x in ans))
    if 'version_logits' in ans[0]:
        result['class_correct']=sum(x['version_logits'][i%2]>x['version_logits'][1-i%2] for i,x in enumerate(ans))
    return result
def novel(ans):
    for g in group(ans,4):assert len({x['id'] for x in g})==1
    return dict(**summary(ans),four=sum(all(x['ok'] for x in g) for g in group(ans,4)),mothers=len(ans)//4,
                **{k:sum(x['ok'] for x in ans if x['split']==k) for k in ('ask34','implicit34','neg34','math34')})
def samples():
    data={}
    sc=[];nv=[];panels=[];chosen=[]
    for f in sorted(P('scores').glob('*.jsonl')):
        phase,seed,k,*label=f.stem.split('-')
        at=int(label[0]) if len(label)>1 else (100 if phase in ['P1','M','F'] else 40)
        label=label[-1]
        ans=list(rows(f))
        meta=dict(phase=phase,seed=int(seed),arm=k,at=at,suite=label)
        assert len(ans)=={'novel34':128,'train':256,'dev':256,'confirm':2048}[label]
        assert all(x['ok'] or 'failure' in x for x in ans)
        key=(phase,int(seed),k,at,label)
        assert key not in data
        data[key]=ans
        if label=='novel34':
            nv.append(dict(**meta,**novel(ans)))
            if phase=='P1':
                p=P('selection')/f'{phase}-{seed}-{k}.json'
                if p.exists() and read(p)['selected']==at:chosen.append(nv[-1])
        else:
            sc.append(dict(**meta,**scope(ans)))
            if label=='confirm':
                for panel in ('near','combo','family'):
                    panels.append(dict(**meta,panel=panel,**scope([x for x in ans if x['id'].split('-')[1]==panel])))
    for file,values in [('scope.csv',sc),('novel.csv',nv),('selected.csv',chosen),('panels.csv',panels)]:table(file,values)
    return data
def paired(data):
    out=[];diff=[]
    def add(name,measure,matrix,alpha=.05):
        x=np.array(matrix,dtype=float)
        assert x.shape[0]==3
        rng=np.random.default_rng(3708)
        avg=x.mean(0)
        draws=avg[rng.integers(0,len(avg),(10000,len(avg)))].mean(1)
        low,high=np.quantile(draws,[alpha/2,1-alpha/2])
        d=x.mean(1)
        out.append(dict(name=name,measure=measure,mothers=len(avg),mean_pp=100*avg.mean(),low=100*low,high=100*high,
                        level=1-alpha,sd_seed_pp=100*d.std(ddof=1),**{f'seed{3711+i}':100*v for i,v in enumerate(d)}))
    def get(a,s,label):
        phase='P1' if a in ['transformer','Taux','S','shuffle','base'] else ('O' if a[1]=='O' else 'mix')
        return data[phase,s,a,100 if phase=='P1' else 40,label]
    def compare(a,b,label):
        name=a+'-'+b
        results=defaultdict(list)
        for seed in range(3711,3714):
            left=get(a,seed,label);right=get(b,seed,label)
            assert [(x['id'],x['split']) for x in left]==[(x['id'],x['split']) for x in right]
            y,z=[np.array([r['ok'] for r in records],int) for records in (left,right)]
            m=4 if label=='novel34' else 8
            results['single'].append((y-z).reshape(-1,m).mean(1))
            results['all'].append(y.reshape(-1,m).prod(1)-z.reshape(-1,m).prod(1))
            if m==8:
                delta=y.reshape(-1,2).prod(1)-z.reshape(-1,2).prod(1)
                results['both'].append(delta.reshape(-1,4).mean(1))
            else:delta=y-z
            diff.append(dict(name=name,suite=label,seed=seed,left=int((delta>0).sum()),right=int((delta<0).sum()),n=len(delta)))
        for metric,mat in results.items():
            add(name,label+'_'+metric,mat,.025 if label=='confirm' and metric=='both' and a[1]=='V' and b[1]=='D' else .05)
        return np.array(results['both'])
    for a,b in [('Taux','transformer'),('Taux','shuffle'),('S','base')]:
        for label in ('novel34','dev'):compare(a,b,label)
    for label in ('novel34','dev','confirm'):
        effects={}
        for arch in 'TL':
            for a,b in [('D','O'),('V','D'),('V','N'),('N','D')]:
                x=compare(arch+a,arch+b,label)
                if (a,b)==('V','D'):effects[arch]=x
        if label!='novel34':add('LV-LD-(TV-TD)',label+'_both',effects['L']-effects['T'])
    table('intervals.csv',out);table('wins.csv',diff)

def training():
    result=[];windows=[]
    from compare_runs import steps
    for d in sorted(P('runs').glob('*-*')):
        rep=read(d/'summary.json');opt=read(d/'settings.json')
        seq=steps(d)
        assert len(seq)==rep['steps']
        for i,r in enumerate(seq):assert r['step']==i+1
        ids=[j for r in seq for j in r.get('ids',[])]
        result.append(dict(job=d.name,**{k:v for k,v in rep.items() if k!='sha256'},
            arms=len(opt['arms']),ratio=rep['scope']/rep['seen'],new_draws=len(ids),unique=len(set(ids)),
            repeated=len(ids)-len(set(ids)),noise_ones=sum(r.get('noise_ones',0) for r in seq),
            batch_hash=hashlib.sha256(''.join(r['batch_id'] for r in seq).encode()).hexdigest()))
        start=0
        for end,r in enumerate(seq,1):
            if r['seen']//20000000==start//20000000 and end<len(seq):continue
            batch=[x for x in seq[:end] if x['seen']>start]
            for k in opt['arms']:
                v=[x for x in batch if x['source']=='scope' and k in ('TV','TN','LV','LN')]
                n=sum(x['n'] for x in batch)
                sv=sum(x['n'] for x in v)
                windows.append(dict(job=d.name,arm=k,seen=r['seen'],steps=len(batch),plan_labels=n*8 if k not in ('base','transformer') else 0,
                    version_labels=sv,code_ce=st.mean(x[k][2] for x in batch),plan_ce=st.mean(x[k][3] for x in batch),
                    version_ce=st.mean(x[k][4] for x in v) if v else None,grad_norm=st.mean(x[k][1] for x in batch),
                    objective=st.mean(x[k][0] for x in batch)))
            start=r['seen']
    table('training.csv',result);table('windows.csv',windows)
if __name__=='__main__':
    data=samples()
    if len(sys.argv)>1:training();paired(data)
