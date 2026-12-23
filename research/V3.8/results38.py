"""Recompute phase tables from isolated outcomes without access to private weights."""
from analyze38 import *
import hashlib

def phase_name(b,d,k):return f'{int(b)//1000000}M-{d}-{k}'

def training(root,dest):
    summary=[]
    records=[]
    learning=[]
    for path in sorted((root/'jobs').glob('*/summary.json')):
        meta=read(path)
        cfg=meta['cfg']
        name=path.parent.name
        history={}
        for log in sorted(path.parent.glob('log-*.jsonl')):
            for event in rows(log):
                i=event['step']
                if i in history:
                    assert history[i]['batch']==event['batch']
                history[i]=event
        assert len(history)==meta['steps'] and history[len(history)]['seen']==meta['seen']
        data=list(history.values())
        ids=[j for r in data if r['source']=='scope' for j in r['ids']]
        scopes=Counter((j//32+(j%8)//4)%4 for j in ids)
        if cfg['data']=='D0':scopes={0:len(ids),1:0,2:0,3:0}
        def digest(source):
            return hashlib.sha256(''.join(r['batch'] for r in data if source or r['source']!='scope').encode()).hexdigest()
        summary.append(dict(job=name,params=cfg['params'],steps=meta['steps'],inputs=meta['seen'],answers=meta['answers'],
               new=meta['new'],new_rows=len(ids),new_unique=len(set(ids)),m_batches=sum(r['source']!='scope' for r in data),
               **{f'style{i}':scopes[i] for i in range(4)},seconds=meta['seconds'],tps=meta['tps'],peak=meta['peak'],
               max_grad=max(r['grad'] for r in data),clip=sum(r['grad']>1. for r in data),
               **{f'ce{i}':r['dev_ce'] for i,r in enumerate(meta['trajectory'],1)},
               all_digest=digest(True),m_digest=digest(False),weight=meta['hashes']['end.pt'],resume=meta['hashes']['resume.pt']))
        for n,t in enumerate(meta['trajectory'],1):
            recent=[r for r in data[:t['step']] if r['source']=='scope'][-40:]
            learning.append(dict(job=name,quarter=n,step=t['step'],seen=t['seen'],g=t['g'],
                dev_ce=t['dev_ce'],scope_batches=len(recent),scope_ce=mean(r['ce'] for r in recent)))
        for r in data:
            records.append(dict(job=name,**{k:r[k] for k in ['step','seen','new','source','answers','g','lr','ce','grad','seconds']}))
    table(dest/'training.csv',summary)
    table(dest/'learning.csv',learning)
    table(dest/'steps.csv',records)

def suites(root,dest):
    results=[];summary=[];pitfalls=[]
    arrays={}
    for d in sorted((root/'outputs').glob('*/scored')):
        b,t,s,k=d.parent.name.split('-')
        arm=phase_name(b,t,k)
        for path in sorted(d.glob('*-normal.jsonl')):
            label=path.stem[:-7]
            allrows=rows(path)
            panels={} if label=='extra' else {label:allrows}
            if label in ['extra','confirm']:
                for r in allrows:panels.setdefault(r['id'].split('-')[0],[]).append(r)
            if label=='confirm':panels['new']=sum([panels[f'new{i}'] for i in range(4)],[])
            for panel,items in panels.items():
                if label!='novel34':
                    for a,b in zip(items[::2],items[1::2],strict=True):
                        assert a['id'][:-1]==b['id'][:-1] and a['id'][-1]+b['id'][-1]=='01'
                ok=[r['ok'] for r in items]
                both=np.array(ok).reshape(-1,2).all(1) if label!='novel34' else np.array(ok)
                arrays.setdefault((arm,panel),{})[s]=both
                stats=dict(arm=arm,seed=s,panel=panel,programs=len(items),passed=sum(ok),n=len(both),success=int(both.sum()),
                    identical=sum(x['tokens']==y['tokens'] for x,y in zip(items[::2],items[1::2])) if label!='novel34' else '',
                    mean_length=mean(len(r['tokens']) for r in items),max_length=max(len(r['tokens']) for r in items),
                    cap=sum(not r['eos'] for r in items),syntax=sum(r['reason']=='syntax' for r in items),
                    timeout=sum(r['reason'] in ('TimeoutError','worker_limit') for r in items),
                    source=sum(ok[::2]) if label!='novel34' else '',transformed=sum(ok[1::2]) if label!='novel34' else '',
                    full=int(both.reshape(-1,4).all(1).sum()) if label not in ('narrow','novel34') else '')
                results.append(stats)
    table(dest/'suites.csv',results)
    for (arm,panel),byseed in sorted(arrays.items()):
        assert len(byseed)==3
        a=np.stack([byseed[s] for s in sorted(byseed)])
        stats=[r for r in results if r['arm']==arm and r['panel']==panel]
        summary.append(dict(arm=arm,panel=panel,**{k:sum(r[k] for r in stats) for k in ('passed','programs','success','n','syntax','cap','timeout')},
            identical=sum(r['identical'] for r in stats) if stats[0]['identical']!='' else '',
            full=sum(r['full'] for r in stats) if stats[0]['full']!='' else '',**{str(i+3811):int(x.sum()) for i,x in enumerate(a)}))
    table(dest/'summary.csv',summary)
    for (arm,panel),byseed in sorted(arrays.items()):
        if panel not in ('new','near','novel34','combo','dev','narrow','old','confirm','new0','new1','new2','new3'):continue
        b,d,k=arm.split('-')
        if d!='D1':continue
        controls=['D1-'+z for z in ('C2','C0','CJ','T','L','G')] if k=='CR' else ['D1-C0'] if k=='C2' else ['D0-'+k] if k in ('L','T') else []
        for c in controls:
            key=(b+'-'+c,panel)
            if key not in arrays:continue
            for s,x in sorted(byseed.items()):
                y=arrays[key][s]
                pitfalls.append(dict(arm=arm,control=key[0],panel=panel,seed=s,wins=int((x>y).sum()),
                                    losses=int((x<y).sum()),ties=int((x==y).sum()),n=len(x)))
    table(dest/'wins.csv',pitfalls)

def interventions(root,dest):
    data=[];signals=[]
    for folder in sorted((root/'probes').iterdir()):
        p,s=probes(folder)
        data.extend(p)
        signals.extend(s)
    table(dest/'intervention.csv',data)
    table(dest/'signals.csv',signals)

def speed(root,dest):
    timing=[];traffic=[]
    for folder in sorted(root.glob('perf[0-9]*')):
        for path in sorted(folder.glob('bench-*.json')):
            obj=read(path)
            for n,t in obj['fixed'].items():
                trials=t['raw']
                assert len(trials)==6
                timing.append(dict(size=folder.name[4:],arm=obj['arm'],batch=n,tps=t['tps'],prefill_ms=t['prefill_ms'],
                    state=trials[0]['state_bytes'],peak=max(r['peak'] for r in trials),
                    **dict(zip(('p50','p95','p99','max'),t['step_quantiles']))))
        with (folder/'traffic.csv').open() as f:traffic.extend(dict(budget=folder.name[4:],**r) for r in csv.DictReader(f))
    table(dest/'fixed.csv',timing)
    table(dest/'traffic.csv',traffic)

if __name__=='__main__':
    root=P(sys.argv[1])
    dest=P(sys.argv[2])
    dest.mkdir(parents=True,exist_ok=True)
    for name in sys.argv[3:]:
        if name=='confirm':confirm(root/'outputs',dest)
        else:{'training':training,'suites':suites,'intervention':interventions,'speed':speed}[name](root,dest)
