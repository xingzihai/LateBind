"""Diagnostic restricted-choice score. Never use these answers for free generation."""
from collections import defaultdict
from evaluate import examples
from tokenizer import Codec, END
from decode import choose, load, prompt, np
from net import encode
from common import write
import argparse

def batch_score(w,mode,rows):
    length=max(len(x)+len(y)-1 for x,y in rows)
    batch=np.zeros((len(rows),length),np.int32)
    at=[]
    for i,(x,y) in enumerate(rows):
        ids=x+y[:-1]
        batch[i,:len(ids)]=ids
        at.extend((i,len(x)-1+j,t) for j,t in enumerate(y))
    h=encode(w,mode,batch,np.zeros_like(batch))[0]
    a,b,y=np.array(at).T
    logits=h[a,b]@w['E'].T
    logits-=logits.max(1,keepdims=True)
    ll=logits[np.arange(len(y)),y]-np.log(np.exp(logits).sum(1))
    return np.bincount(a,weights=ll)

def contrast(w,mode,c,split):
    queries=[r for r in examples(split) if r['i']==0]
    pairs=[]
    for u,v in zip(queries[::2],queries[1::2]):
        assert u['group']==v['group'] and u['q']==v['q'] and u['refs']!=v['refs']
        options=[c.encode(r['refs'][0])+[END] for r in [u,v]]
        seq=[prompt(c,r['text'],r['q'])[0] for r in [u,v]]
        pairs.append((u['kind'],[(x,y) for x in seq for y in options]))
    pairs.sort(key=lambda r:max(len(x)+len(y) for x,y in r[1]))
    groups=defaultdict(list)
    for off in range(0,len(pairs),8):
        part=pairs[off:off+8]
        values=batch_score(w,mode,[xy for _,rows in part for xy in rows]).reshape(-1,4)
        for (kind,_),(aa,ab,ba,bb) in zip(part,values):
            # Candidate score = sum log p(token), including explicit end.
            # Selecting the correct joint assignment cancels fixed answer priors.
            d=(aa-ab)+(bb-ba)
            row=[(int(aa>ab)+int(bb>ba))/2, float(aa>ab and bb>ba),
                 1 if d>1e-5 else 0 if d < -1e-5 else .5,float(abs(d)<=1e-5)]
            groups[kind].append(row)
            groups['all'].append(row)
    out={}
    for k,v in groups.items():
        a=np.array(v)
        out[k]=dict(pairs=len(v),**dict(zip(['individual','both','assignment','ties'],a.mean(0).tolist())))
        # Each row is a pair. 5000 replicates for descriptive intervals.
        rng=np.random.default_rng(1507)
        z=np.concatenate([a[rng.integers(len(v),size=(100,len(v))),2].mean(1) for _ in range(50)])
        out[k]['assignment_ci']=np.quantile(z,[.025,.975]).tolist()
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode')
    args=p.parse_args()
    path,meta=choose(args.mode)
    w,c=load(path),Codec.load()
    for split in ['scenes-tune','scenes-challenge']:
        report=contrast(w,args.mode,c,split)
        print(args.mode,split,report['all'],flush=True)
        write(path.parent/(split+'.contrast.json'),dict(**meta,scores=report))
