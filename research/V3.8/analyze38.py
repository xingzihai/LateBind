"""No program execution. Read only scored records and saved teacher-forcing probes."""
import csv,sys,json,math
from pathlib import Path as P
from statistics import mean,median
from collections import Counter
import numpy as np

def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(t) for t in p.read_text().splitlines()]
def table(dest,data):
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def quantile(a,q):return sorted(a)[max(0,math.ceil(q*len(a))-1)]
def counts(seq,forms=4):
    a=np.array([r['ok'] for r in seq])
    assert len(a)%(2*forms)==0
    both=a.reshape(-1,forms,2).all(2)
    return dict(n=len(a),passed=int(a.sum()),source=int(a[::2].sum()),transformed=int(a[1::2].sum()),
        paired=int(both.sum()),pairs=a.size//2,all8=int(both.all(1).sum()) if forms==4 else None,mothers=len(both),
        eos=sum(r['eos'] for r in seq),cap=sum(not r['eos'] for r in seq),
        syntax=sum(r['reason']=='syntax' for r in seq),
        timeout=sum(r['reason'] in ('TimeoutError','worker_limit') for r in seq))

def probes(folder):
    data=[];metrics=[]
    for f in sorted(folder.glob('*-forced.jsonl')):
        label=f.stem.split('-')[0]
        teacher=rows(f)
        def free(mode):return rows(folder/'scored'/f'{label}-{mode}.jsonl')
        orig=free('normal')
        assert [x['id'] for x in orig]==[x['id'] for x in teacher]
        for mode in ['clone','normal','off','swap','reverse']:
            rec=free(mode)
            assert [x['id'] for x in orig]==[x['id'] for x in rec]
            if mode=='clone':assert orig==rec
            for task,a,b in [('free',orig,rec),('forced',[t['normal'] for t in teacher],[t[mode] for t in teacher])]:
                lost=sum(x['ok'] and not y['ok'] for x,y in zip(a,b))
                saved=sum(not x['ok'] and y['ok'] for x,y in zip(a,b))
                data.append(dict(run=folder.name,label=label,task=task,mode=mode,n=len(a),passed=sum(x['ok'] for x in b),
                                 lost=lost,saved=saved,changed=sum(x!=y for x,y in zip(a,b)) if task=='free' else sum(x['top']!=y['top'] for x,y in zip(a,b))))
        for k in ['a','b','r','energy','ratio','key_norm','query_norm','key_query']:
            if len(k)==1:arr=[x for t in teacher for x in t['gates'][k]]
            elif k in ('key_norm','key_query'):arr=[x for t in teacher for x in t[k]]
            else:arr=[t[k] for t in teacher]
            metrics.append(dict(run=folder.name,label=label,key=k,n=len(arr),mean=mean(arr),p05=quantile(arr,.05),
                           p50=median(arr),p95=quantile(arr,.95)))
    return data,metrics

def pilots(root,out):
    records=[]
    for arm in root.iterdir():
        if not (arm/'summary.json').exists():continue
        meta=read(arm/'summary.json')
        log={}
        for f in sorted(arm.glob('steps*.jsonl')):
            for r in rows(f):log[r['step']]=r
        assert len(log)==meta['steps']
        for stats in meta['stats']:
            j=stats['step']
            seq=rows(root/'scored'/f'{arm.name}-gen-{j}.jsonl')
            batch=[log[i] for i in range(j-7,j+1)]
            records.append(dict(arm=arm.name,step=j,seen=log[j]['seen'],exact=stats['exact'],
                   ce_last8=mean(t['ce'] for t in batch),max_grad=max(log[i]['grad'] for i in range(1,j+1)),
                   **counts(seq,1)))
    table(out,sorted(records,key=lambda r:(r['arm'],r['step'])))

def confirm(root,dest):
    raw={};panels=[]
    for f in sorted(root.glob('*/scored/confirm-normal.jsonl')):
        budget,d,s,k=f.parents[1].name.split('-')
        answers=rows(f)
        assert len(answers)==2048
        bypanel={}
        for r in answers:bypanel.setdefault(r['id'].split('-')[0],[]).append(r)
        assert set(bypanel)=={'combo','near','new0','new1','new2','new3'}
        new=sum((bypanel['new'+str(j)] for j in range(4)),[])
        for name,a in list(bypanel.items())+[('new',new),('all',answers)]:
            panels.append(dict(budget=budget,data=d,seed=s,arm=k,panel=name,**counts(a)))
        raw.setdefault((budget,d,k),{})[int(s)]=np.array([r['ok'] for r in new]).reshape(4,32,4,2).all(-1)
    table(dest/'panels.csv',panels)
    intervals=[]
    rng=np.random.default_rng(3881)
    idx=rng.integers(0,32,(4,10000,32))
    for b,d,k in raw:
        comparison=['C2','CJ','T','L','G','C0'] if k=='CR' else ['C0'] if k=='C2' else [k] if d=='D1' and k in 'TL' else []
        for control in comparison:
            key=(b,'D0' if k==control else d,control)
            if key not in raw:continue
            def stack(data):return np.stack([data[s] for s in (3811,3812,3813)]).astype(float)
            x=stack(raw[b,d,k]);y=stack(raw[key])
            delta=(x-y).mean((0,3))*100
            sims=np.stack([delta[j][idx[j]].mean(1) for j in range(4)]).mean(0)
            lo,hi=np.percentile(sims,[2.5,97.5])
            intervals.append(dict(budget=b,arm=d+k,control=key[1]+control,points=delta.mean(),lower=lo,upper=hi,
                wins=int((x>y).sum()),losses=int((x<y).sum()),**{'omit'+str(j):np.delete(delta,j,0).mean() for j in range(4)},
                **{str(3811+i):100*(x[i]-y[i]).mean() for i in range(3)}))
    table(dest/'intervals.csv',intervals)

if __name__=='__main__':
    mode,out,*paths=sys.argv[1:]
    out=P(out)
    if mode=='probe':
        z=[probes(P(f)) for f in paths]
        table(out/'intervention.csv',sum((x for x,y in z),[]))
        table(out/'signals.csv',sum((y for x,y in z),[]))
    if mode=='pilot':pilots(P(paths[0]),out)
    if mode=='confirm':confirm(P(paths[0]),out)
