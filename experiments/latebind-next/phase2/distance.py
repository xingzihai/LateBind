"""Post-hoc distance stress. No target-dependent selection; dev only."""
from memory_eval import config,load,prepare,read,OUT,REPORT,np,prepare_inputs,Recurrent,complete,copy,greedy,metric,title,write
from common import digest
from collections import defaultdict
import random

def run(ablate=False):
    w=load(OUT/'mix-read-span-11.npz')
    theta=load(OUT/'mix-read-span-11-router.npz')['theta']
    c=prepare('char')
    # Two paired groups per (kind, familiarity combination), all answer lengths eligible.
    groups=defaultdict(list)
    for r in read(OUT/'dev.jsonl'):
        if r['kind']!='cmrc': groups[(r['kind'],r['novel'],r['pool'])].append(r)
    assert len(groups)==48
    rows=[]
    rng=random.Random(2961)
    for v in groups.values():
        for j in rng.sample(range(len(v)//2),2): rows+=v[j*2:j*2+2]
    assert len(rows)==192
    template='远处传来一阵风声。天空飘过几朵白云。路边的小花开了。阳光照在草地上。'
    assert len(c.encode(template))==len(template)
    conditions={'clean':('','')}
    for size in (2,6):
        pad=template*size
        conditions['prefix-'+str(len(pad))]=(pad,'')
        conditions['suffix-'+str(len(pad))]=('',pad)
    specs=[('fifo',None,'float32'),('fifo',8,'float32'),('learned',8,'float32'),('learned',32,'int8'),('fifo',64,'float32')]
    if ablate:
        specs=[('learned',8,'float32',rate) for rate in (.985,.997,1.)]
    results={}
    original={}
    for condition,(pref,suff) in conditions.items():
        preds={spec:[] for spec in specs}
        for off in range(0,len(rows),16):
            b=rows[off:off+16]
            ids,lens,n=prepare_inputs(c,[(pref+r['text']+suff,r['q']) for r in b])
            cell=Recurrent(w,'read',len(b))
            h=cell.ingest(ids,lens)
            query=h[np.arange(len(b)),lens-1]
            for spec in specs:
                K=spec[1]
                if K is None: keys,pay=complete(ids,n,h,4)
                else:
                    keys=np.zeros((len(b),K,256),'f')
                    pay=np.zeros((len(b),K,4),'i')
                    for i,count in enumerate(n):
                        s=config(spec[:3],theta,4,count)
                        if ablate: s.retention=spec[-1]
                        for j in range(count): s.add(h[i,j+3],ids[i,j+3])
                        keys[i],pay[i]=s.readout()
                other=copy.copy(cell)
                other.state=cell.state.copy()
                toks,_=greedy(w,other,query,keys,pay,'span')
                preds[spec].extend(c.decode(t,False) for t in toks)
        results[condition]={}
        for spec,ans in preds.items():
            d=metric(rows,ans)
            ok=np.array([z==r['a'] for r,z in zip(rows,ans,strict=True)])
            if condition=='clean': original[spec]=ok
            both=ok&original[spec]
            results[condition][str(spec[-1]) if ablate else title(*spec)]=dict(n=len(rows),hits=int(ok.sum()),correct_in_both=int(both.sum()),
                retained=float(both.sum()/original[spec].sum()),literal=d['by_type']['literal'],pair_accuracy=d['pair_accuracy'])
        print(condition,[v['hits'] for v in results[condition].values()],flush=True)
    write(REPORT/('decay.json' if ablate else 'distance.json'),dict(groups=[r['group'] for r in rows[::2]],seed=2961,
        model=digest(OUT/'mix-read-span-11.npz'),scores=results))
if __name__=='__main__':
    import sys
    run('--decay' in sys.argv)
