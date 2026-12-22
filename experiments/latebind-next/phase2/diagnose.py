"""Score strict full strings. Predict before loading any references into the evaluator."""
import time,json,sys,collections
from shortcuts import *
from address import job,params,inputs,extract,objective,prepare,np
from decode import load
from common import digest,dump,key
from pathlib import Path

def measures(rows,pred):
    grouped=defaultdict(list)
    for r,z in zip(rows,pred,strict=True):
        s,tag,j,k,kind,t,q,y=r
        grouped[s,tag].append((j,k,kind,y,z))
    out=[]
    for (s,tag),items in grouped.items():
        orig={(j,k):(a,p) for j,k,_,a,p in grouped[s,'base']}
        docs=defaultdict(list)
        c=Counter()
        for j,k,kind,a,z in items:
            a0,z0=orig[j,k]
            ok=int(z==a)
            both=int(ok and z0==a0)
            c['n']+=1
            c['hits']+=ok
            if a not in SPECIAL:
                c['concrete_n']+=1
                c['concrete_hits']+=ok
            docs[j].append(ok)
            for label,k1 in zip(SPECIAL,('unknown','conflict')):
                c[k1+'_tp']+=int(z==a==label)
                c[k1+'_true']+=int(a==label)
                c[k1+'_called']+=int(z==label)
            changed=a!=a0
            if tag!='base':
                group='change' if changed else 'keep'
                c[group+'_n']+=1
                c[group+'_original_ok']+=int(z0==a0)
                c[group+'_both']+=both
                c[group+'_output_changed']+=int(z!=z0)
        c['docs']=len(docs)
        c['all_docs']=sum(map(all,docs.values()))
        if s.startswith('legacy'):
            lookup={(j,k):(a,z) for j,k,_,a,z in items}
            for (j,k),(a,z) in lookup.items():
                if j%2: continue
                b,w=lookup[j+1,k]
                if a==b: continue
                c['pair_n']+=1
                c['pair_hits']+=int(z==a and w==b)
                c['pair_switched']+=int(z!=w)
        out.append(dict(split=s,variant=tag,**c))
    return out

def score_model(m,seed,o,r,scope):
    name=job(m,seed,o,r)
    path=params(m,seed,o,r)
    if path.parent==RUN:
        expected=json.loads((ROOT/'modern/reports/paired.json').read_text())['weights']
        assert digest(path)==expected[f'{m}-{seed}']
    data=OUT/'diagnostics.jsonl'
    rows=list(read(data))
    if scope=='short':
        rows=[x for x in rows if x[0]!='legacy-challenge']
    queries=sorted(set((x[5],x[6]) for x in rows),key=lambda x:(len(x[0])+len(x[1]),x))
    w=load(path)
    c=prepare('char')
    # Progress in 1024 prompt shards. Shard identity binds model, vocabulary, input and code.
    stamp=key(''.join([digest(f) for f in (data,path,Path(__file__),RUN/'vocab.json',Path(__file__).with_name('address.py'))])+scope)
    work=OUT/(name+'-'+scope)
    work.mkdir(exist_ok=True)
    pred={}
    for i in range(0,len(queries),1024):
        part=queries[i:i+1024]
        shard=work/f'{stamp}-{i}.json'
        if not shard.exists():
            result=[]
            for j in range(0,len(part),32):
                batch=part[j:j+32]
                idx=objective(w,m,inputs(c,batch),offset=o)
                result.extend(extract(t,*a) for (t,_),a in zip(batch,idx))
            write(shard,result)
        pred.update(zip(part,json.loads(shard.read_text()),strict=True))
        if i%8192==0: print(name,i,len(queries),flush=True)
    answers=[pred[t,q] for *_,t,q,y in rows]
    stats=measures(rows,answers)
    write(OUT/(name+'.scores'),dict(name=name,scope=scope,stamp=stamp,stats=stats))
    dump(OUT/(name+'.answers'),answers)
    print('done',name,[(x['split'],x['hits']) for x in stats if x['variant']=='base'])

if __name__=='__main__':
    m,s,o,r,scope=sys.argv[1:]
    score_model(m,int(s),o,int(r),scope)
