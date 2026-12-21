"""Replay original row choices, keeping no external raw records. Run with local training sources."""
from pathlib import Path
import json,csv,collections,random,hashlib,sys
D=Path('research/V3.4')
S=Path('runs')
sys.path.insert(0,'LateBind-Coder-V2')
from dataset import Codec
read=lambda p:json.loads(p.read_bytes())
cfg=read(D/'configs/training_runs.json')
exp=read(D/'metrics/experiment_summary.json')
def records(k):
    if k in ('V2','V30','V31','C0','P0','P1'):
        base=S/'r1-v1'/('control' if k in ('V2','C0','P0') else 'candidate')
        c=Codec(read(base/'vocab.json'))
        for r in map(json.loads,open(base/'train.jsonl')):
            ids,p=c.pair(r)
            yield {'oci':'oci','mbpp-train':'mbpp'}.get(r['group'],'mix'),p,ids
    else:
        d=S/('v'+k[1:]+'-100m')/'data'
        for f in (['parent','more'] if k=='V34' else ['batches','external']+(['additions'] if k=='V33' else [])):
            path=d/(f+'.jsonl')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==read(d/'manifest.json')['hashes'][path.name]
            for x in map(json.loads,path.open()):yield x[:3]
def run(k):
    b=exp[k]
    pools=collections.defaultdict(lambda:collections.defaultdict(list))
    for ix,(src,p,seq) in enumerate(records(k)):
        width=((len(seq)-2)//16+1)*16
        pools[src][width].append((ix,min(len(seq),width),len(seq)-p))
    banks={s:(list(v),[n*len(g) for n,g in v.items()]) for s,v in pools.items()}
    draws={s:collections.Counter() for s in pools}
    ans=0
    for path in sorted((D/b['raw']).glob('steps*.jsonl')):
        for x in map(json.loads,path.open()):
            i=x['step']-1
            s=x['source']
            rng=random.Random(b['seed']+1000003*i)
            w=rng.choices(*banks[s])[0]
            chunk=rng.choices(pools[s][w],k=max(1,b['padded_batch']//w))
            ans+=sum(a[2] for a in chunk)
            assert (ans,sum(a[1] for a in chunk),len(chunk)*w)==(x['answers'],x['nonpad'],x['padded']),(k,i,ans,x)
            draws[s].update(a[0] for a in chunk)
    meta={h:b[h] for h in ['experiment','version','device','seed','budget_tokens','seen']}
    for s in list(pools)+['ALL']:
        ct=draws[s] if s!='ALL' else collections.Counter({k:v for src in draws.values() for k,v in src.items()})
        n=sum(len(g) for key,src in pools.items() if key==s or s=='ALL' for g in src.values())
        yield dict(**meta,source=s,rows=n,samples=ct.total(),distinct_indices=len(ct),unused=n-len(ct),
                   draws_after_first=ct.total()-len(ct),max_times=max(ct.values()),mean_draws_per_row=ct.total()/n)
data=[]
for k in ['V2','P0','P1','C0','V30','V31','V32','V33','V34']:
    data.extend(run(k))
    print(k,list(data[-1].values())[-6:],flush=True)
with open(D/'metrics/sampling.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
    w.writeheader()
    w.writerows(data)

