from analyze37 import *

def analyze():
    sc=[];nov=[];sel=[];preds={}
    for f in sorted(P('supplement/scores').glob('*.jsonl')):
        phase,seed,k,*label=f.stem.split('-')
        at=int(label[0]) if len(label)>1 else 100
        label=label[-1]
        ans=list(rows(f))
        meta=dict(phase=phase,seed=int(seed),arm=k,at=at,suite=label)
        if label=='novel34':
            nov.append(dict(**meta,**novel(ans)))
            info=read(P('selection')/f'F1-{seed}-{k}.json')
            if info['selected']==at:sel.append(nov[-1])
            if at==100:preds[int(seed),k]=np.array([int(x['ok']) for x in ans])
        else:sc.append(dict(**meta,**scope(ans)))
    assert len(sc)==len(sel)==15 and len(nov)==75
    for name,data in [('novel',nov),('scope',sc),('selected',sel)]:table('supplement/'+name+'.csv',data)
    out=[]
    for control in ['transformer','shuffle']:
        for metric in ['single','four']:
            def model(seed,k):
                a=preds[seed,k].reshape(-1,4)
                return a.mean(1) if metric=='single' else a.prod(1)
            diff=np.array([model(s,'Taux')-model(s,control) for s in range(3711,3714)])
            rng=np.random.default_rng(3708)
            lo,hi=np.quantile(diff.mean(0)[rng.integers(0,32,(10000,32))].mean(1),[.025,.975])
            out.append(dict(control=control,metric=metric,mean=100*diff.mean(),low=100*lo,high=100*hi))
    table('supplement/intervals.csv',out)
    from compare_runs import steps
    runs=[];win=[]
    for d in sorted(P('supplement').glob('P1-*')):
        opt,rep=read(d/'settings.json'),read(d/'summary.json')
        seq=steps(d)
        assert len(seq)==rep['steps']
        runs.append(dict(job=d.name.replace('P1','F1'),**{k:v for k,v in rep.items() if k!='sha256'}))
        for j in range(5):
            part=[r for i,r in enumerate(seq) if (seq[i-1]['seen'] if i else 0)//20000000==j]
            for k in opt['arms']:
                win.append(dict(job=d.name.replace('P1','F1'),at=(j+1)*20,arm=k,
                    grad=st.mean(r[k][1] for r in part),code=st.mean(r[k][2] for r in part),
                    aux=st.mean(r[k][3] for r in part),plan_labels=sum(r['n'] for r in part)*8 if k not in ('transformer','base') else 0))
    table('supplement/training.csv',runs);table('supplement/windows.csv',win)
if __name__=='__main__':analyze()
