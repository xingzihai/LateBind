"""Compute D eligibility from development outputs only. No confirmation file access."""
from pathlib import Path as P
import json,sys,shutil
from statistics import mean

def read(p):return json.loads(P(p).read_text())
def both(f):
    scores=[json.loads(r)['ok'] for r in f.read_text().splitlines()]
    assert len(scores)==(64 if f.name.startswith('narrow') else 512)
    return mean(a and b for a,b in zip(scores[::2],scores[1::2]))

seeds=[3811,3812,3813]
arms=['CR','C2','C0','T','L']
def decision():
    info={}
    for k in arms:
        records=[]
        for seed in seeds:
            job=f'8000000-D1-{seed}-{k}'
            meta=read(P('jobs')/job/'summary.json')
            assert meta['seen']>=8000000 and len(meta['trajectory'])==4
            folder=P('outputs')/job/'scored'
            records.append(dict(seed=seed,train=both(folder/'narrow-normal.jsonl'),
                dev=both(folder/'dev-normal.jsonl'),q3=meta['trajectory'][2]['dev_ce'],end=meta['trajectory'][3]['dev_ce']))
        info[k]=dict(records=records,**{key:mean(r[key] for r in records) for key in ('train','dev','q3','end')})
    a,b=info['CR'],info['C2']
    pos=sum(x['dev']>y['dev'] for x,y in zip(a['records'],b['records']))
    first=min(a['train'],b['train'])>.80 and a['dev']-b['dev']>=.03 and pos>=2
    under=[k for k,s in info.items() if s['train']<=.8 and s['end']<=.95*s['q3']]
    return dict(arms=info,positive=pos,first=first,second=under,eligible=first or len(under)>=2)

if __name__=='__main__':
    d=decision()
    print(json.dumps(d,indent=2))
    if sys.argv[1]=='record':
        with open('decision.json','x') as f:json.dump(d,f,indent=2)
    elif sys.argv[1]=='extend':
        assert d==read('decision.json') and d['eligible'] and not P('seal38.json').exists()
        gate=read('gate38.json')
        assert all(j[-1]==8000000 for j in gate['jobs'])
        assert shutil.disk_usage('.').free>14*2**30
        shutil.copyfile('gate38.json','gate8.json')
        gate['jobs']+=[[k,s,'D1',40000000] for s in seeds for k in arms]
        gate['extended']=d
        with open('gate-next.json','x') as f:json.dump(gate,f,indent=2)
        P('gate-next.json').replace('gate38.json')
