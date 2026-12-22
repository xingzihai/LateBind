"""Matched inference ablations. Quality uses vectorized prefill, timing streams the prefix."""
from slots import *
from mix_eval import metric
import argparse,copy,random,resource
from common import dump,read
from composition import KINDS

def choices():
    return [('fifo',0,'float32')]+[(policy,k,'float32') for k in (8,16,32,64) for policy in ('fifo','learned')]+[
        ('learned',32,'float16'),('learned',32,'int8'),('fifo',None,'float32')]

def title(policy,k,prec): return f'{policy}-{k if k is not None else "all"}-{prec}'
def config(spec,theta,L,n):
    policy,k,prec=spec
    return Slots(n if k is None else k,L=L,policy=policy,precision=prec,router=theta if policy=='learned' else None)

def fixed(mode,head,seed,split,theta,w,c):
    rows=[r for r in read(OUT/(split+'.jsonl')) if r['kind']!='cmrc']
    rows.sort(key=lambda r:len(r['text'])+len(r['q']))
    L=1 if head=='token' else 4
    allpred={spec:[] for spec in choices()}
    stats={k:np.zeros(4,dtype='int64') for k in choices()}
    for off in range(0,len(rows),32):
        b=rows[off:off+32]
        ids,lens,n=prepare_inputs(c,[(r['text'],r['q']) for r in b])
        cell=Recurrent(w,mode,len(b))
        h=cell.ingest(ids,lens)
        query=h[np.arange(len(b)),lens-1]
        for spec in choices():
            K=spec[1]
            if K is None:
                keys,payload=complete(ids,n,h,L)
                stats[spec]+=np.array([n.sum(),n.sum(),0,0])
            else:
                keys=np.zeros((len(b),K,256),'f')
                payload=np.zeros((len(b),K,L),np.int32)
                if K:
                    for i,count in enumerate(n):
                        s=config(spec,theta,L,count)
                        for j in range(count): s.add(h[i,j+3],ids[i,j+3])
                        keys[i],payload[i]=s.readout()
                        stats[spec]+=s.counts
            other=copy.copy(cell)
            other.state=cell.state.copy()
            tokens,_=greedy(w,other,query,keys,payload,head)
            allpred[spec].extend(c.decode(t,False) for t in tokens)
    out={}
    for spec,pred in allpred.items():
        result=metric(rows,pred)
        out[title(*spec)]=dict(accuracy=result['by_type']['all_synthetic']['em'],
            concrete_span=result['by_type']['literal']['em'],composition=result['by_type']['composed']['em'],
            special=result['by_type']['special']['em'],pairs=result['pair_accuracy'],
            writes=stats[spec].tolist(),allocation=config(spec,theta,L,64).sizes())
    return out

def latency(mode,head,seed,theta,w,c):
    # Use a common set of 24 untouched development prompts. No timing-based model selection.
    b=list(read(OUT/'dev.jsonl'))[:24]
    assert {r['kind'] for r in b}==set(KINDS)
    L=1 if head=='token' else 4
    rng=random.Random(741)
    results={spec:[] for spec in choices()}
    for row in b[:1]+b:
        specs=choices()
        rng.shuffle(specs)
        for spec in specs:
            start=time.perf_counter()
            s=config(spec,theta,L,len(row['text']))
            cell=Recurrent(w,mode,1)
            def step(tok): return cell.ingest(np.asarray([[tok]],np.int32))[0,0]
            for x in (BOS,CTX,TURN): step(x)
            for letter in row['text']:
                tok=c.ids[letter]
                s.add(step(tok),tok)
            for x in [Q]+c.encode(row['q'])+[A]: z=step(x)
            keys,pay=s.readout()
            before=time.perf_counter()
            tokens,_=greedy(w,cell,z[None],keys[None],pay[None],head)
            answer_text=c.decode(tokens[0],False)
            after=time.perf_counter()
            results[spec].append([before-start,after-before,after-start,len(tokens[0]),int(answer_text==row['a'])])
    out={}
    for spec,samples in results.items():
        p,d,e,n,h=np.asarray(samples[1:]).T
        out[title(*spec)]=dict(n=len(e),prefill_med_ms=float(np.median(p)*1000),
            decode_med_ms=float(np.median(d)*1000),e2e_p50_ms=float(np.median(e)*1000),
            e2e_p95_ms=float(np.percentile(e,95)*1000),emitted=int(n.sum()),hits=int(h.sum()),
            requests_s=len(e)/e.sum(),correct_s=h.sum()/e.sum(),tokens_per_decode_s=n.sum()/d.sum())
    return out

def run(head,split,measure):
    mode='read'
    path=OUT/f'mix-read-{head}-11.npz'
    r=OUT/f'mix-read-{head}-11-router.npz'
    w,c=load(path),prepare('char')
    theta=load(r)['theta'] if r.exists() else train_router(mode,head)
    report=fixed(mode,head,11,split,theta,w,c)
    write(REPORT/f'slots-{head}-{split}.json',dict(scores=report,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(head,split,[(k,round(v['accuracy'],4)) for k,v in report.items()],flush=True)
    if measure:
        t=latency(mode,head,11,theta,w,c)
        write(REPORT/f'latency-{head}.json',dict(timings=t,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('head',choices=['token','span'])
    p.add_argument('--split',default='dev',choices=['dev','confirm'])
    p.add_argument('--measure',action='store_true')
    a=p.parse_args()
    run(a.head,a.split,a.measure)
