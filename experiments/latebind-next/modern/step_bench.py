"""Interleaved CPU cache step timing. Excludes prefill and cache setup."""
import copy, random, time, platform
from common import RUN, write
from decode import Cache, choose, load, np
from net import CFG

def clone(c):
    x=copy.copy(c)
    if c.mode=='attention':
        # Cache.step replaces the tuple. The source K and V arrays are read only.
        x.state=list(c.state)
    else:
        x.state=[[a.copy() for a in layer] for layer in c.state]
    return x

def bench():
    rng=random.Random(7)
    modes=list(CFG['models'])
    weights={m:load(choose(m)[0]) for m in modes}
    result=dict(numpy=np.__version__,python=platform.python_version(),fp32=True,warmup=5,
                iterations=50,step_includes_logits=True,by_shape={})
    ids=np.random.default_rng(7).integers(264,8192,size=(8,512))
    for batch in (1,8):
        for length in (64,128,256,512):
            prefix=ids[:batch,:length-1].tolist()
            x=ids[:batch,length-1]
            starts={mode:Cache(weights[mode],mode,prefix) for mode in weights}
            modes=list(weights)+['attention_reserved']
            pre=clone(starts['attention'])
            pre.reserve_attention(length)
            starts['attention_reserved']=pre
            # The measured step overwrites exactly the same unused slot every time.
            a=clone(pre).step(x)
            b=clone(starts['attention']).step(x)
            assert np.max(abs(a-b))<1e-4
            sizes={}
            samples={m:[] for m in modes}
            for rep in range(-5,50):
                rng.shuffle(modes)
                for mode in modes:
                    c=clone(starts[mode])
                    start=time.perf_counter_ns()
                    logits=c.step(x)
                    elapsed=time.perf_counter_ns()-start
                    assert np.isfinite(logits).all() and c.pos==length
                    n=sum(a.nbytes for layer in c.state for a in layer)
                    expected=dict(read=8192,post=8192,multi=88064,attention=length*16384,attention_reserved=length*16384)
                    assert n==expected[mode]*batch
                    sizes[mode]=n
                    if rep>=0: samples[mode].append(elapsed/1e6)
            key=f'{batch}x{length}'
            result['by_shape'][key]={m:dict(history_bytes=sizes[m],
                p50_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95))) for m,v in samples.items()}
            print(key,result['by_shape'][key],flush=True)
            del starts
    write(RUN/'step-bench.json',result)

if __name__=='__main__': bench()
