"""Paired scene bootstrap for the exploratory extractive models. No training here."""
import argparse, json
from collections import defaultdict
from pointer import evaluate, prepare, RUN, examples, norm, np, write
from decode import load
from common import digest, REPORT

def assess(name):
    mode=name.split('-')[1]
    items=list(examples('scenes-tune'))
    rows=[(r['text'],r['q'],r['refs'][0]) for r in items]
    path=RUN/(name+'.npz')
    pred,stats=evaluate(mode,load(path),prepare('char'),rows)
    assert stats==json.loads((RUN/(name+'.json')).read_text())['tune']
    by_pair=defaultdict(list)
    for r,y in zip(items,pred):
        by_pair[r['group']].append(int(norm(y)==norm(r['refs'][0])))
    assert all(len(x)==6 for x in by_pair.values()) and len(by_pair)==512
    write(RUN/(name+'.hits'),dict(sha256=digest(path),hits={k:sum(v) for k,v in by_pair.items()}))

def summarize():
    runs={}
    for m in ['read','attention']:
        for seed in [11,23,47]:
            name='pointer-'+m+('' if seed==11 else '-'+str(seed))
            runs[m,seed]=json.loads((RUN/(name+'.hits')).read_text())
    keys=sorted(runs['read',11]['hits'])
    assert all(sorted(r['hits'])==keys for r in runs.values())
    def values(m,seed): return np.array([runs[m,seed]['hits'][k]/6 for k in keys])
    diff=np.array([values('read',s)-values('attention',s) for s in [11,23,47]])
    rng=np.random.default_rng(411)
    ids=rng.integers(len(keys),size=(5000,len(keys)))
    result=dict(groups=len(keys),replicates=len(ids),weights={m+'-'+str(s):r['sha256'] for (m,s),r in runs.items()})
    for label,v in zip(['11','23','47','mean_fixed_seeds'],[*diff,diff.mean(0)]):
        result[label]=dict(delta=float(v.mean()),sample_ci=np.quantile(v[ids].mean(1),[.025,.975]).tolist())
        print(label,result[label])
    write(REPORT/'paired.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',nargs='?')
    args=p.parse_args()
    if args.name: assess(args.name)
    else: summarize()
