import random
from collections import Counter,defaultdict
from common import *
from labels34 import labels,FIELDS
from binding32 import codec
from train36 import CYCLE
import torch

def shuffle(data):
    groups=defaultdict(list)
    plans=[]
    for i,(src,p,t,l) in enumerate(corpus(data)):
        groups[src].append(i)
        plans.append(l)
    rng=random.Random(37107)
    perm=[0]*len(plans)
    for ids in groups.values():
        donor=ids.copy()
        rng.shuffle(donor)
        for i,j in zip(ids,donor):perm[i]=j
    changed=Counter()
    for i,j in enumerate(perm):
        changed['row']+=int(plans[i]!=plans[j])
        for f,u,v in zip(FIELDS,plans[i],plans[j]):changed[f]+=int(u!=v)
    return [plans[j] for j in perm],dict(seed=37107,n=len(perm),changed=changed,
                   sha256=hashlib.sha256(json.dumps(perm).encode()).hexdigest())

def stream(data,seed,phase,scope):
    old=phase=='P1'
    shuffled,stats=shuffle(data) if old else (None,{})
    pools=defaultdict(lambda:defaultdict(list))
    for i,(src,p,t,l) in enumerate(corpus(data)):
        width=((len(t)-2)//16+1)*16
        target=l+(shuffled[i] if old else [-100,-100])
        pools[src][width].append((t,p,target,i))
    if phase=='mix':
        c=codec(data)
        assert sha(scope)==read(HERE/'splits.json')['train']['sha256']
        tasks=list(rows(scope))
        # Independent cross-mother donors with exact global balance.
        rng=random.Random(37207)
        perm=list(range(len(tasks)))
        rng.shuffle(perm)
        for i,j in enumerate(perm):
            if i//8==j//8:
                while True:
                    k=rng.randrange(len(tasks))
                    if k//8!=j//8 and perm[k]//8!=i//8:
                        perm[i],perm[k]=perm[k],j
                        break
        assert all(i//8!=j//8 for i,j in enumerate(perm))
        stats=dict(seed=37207,n=len(perm),changed=sum((i^j)&1 for i,j in enumerate(perm)),
                   sha256=hashlib.sha256(json.dumps(perm).encode()).hexdigest())
        for i in range(0,len(tasks),2):
            pair=[]
            for j in (i,i+1):
                r=tasks[j]
                t,p=c.pair(r)
                assert r['version']==j%2
                target=list(labels(r['sig']+'\n'+r['body']))+[j%2,perm[j]%2]
                pair.append((t,p,target,j))
            width=((max(len(v[0]) for v in pair)-2)//16+1)*16
            pools['scope'][width].append(pair)
    banks={s:(list(g),[n*len(a) for n,a in g.items()]) for s,g in pools.items()}
    def get(i,seen,new):
        src=CYCLE[i%len(CYCLE)]
        rng=random.Random(seed+1000003*i)
        if phase=='mix' and 5*new<seen:src='scope'
        span=rng.choices(*banks[src])[0]
        part=rng.choices(pools[src][span],k=4096//span//(2 if src=='scope' else 1))
        if src=='scope':part=[v for pair in part for v in pair]
        ids=torch.tensor([s+[0]*(span+1-len(s)) for s,_,_,_ in part],dtype=torch.long)
        y=ids[:,1:].clone()
        y[torch.arange(span)[None,:]<torch.tensor([p-1 for _,p,_,_ in part])[:,None]]=-100
        y[y==0]=-100
        return src,ids[:,:-1].contiguous(),y,torch.tensor([a for _,_,a,_ in part]),[i for *_,i in part]
    return get,stats
