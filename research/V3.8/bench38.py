"""Synchronous in-process greedy benchmark. No grading in the timed section."""
from run38 import *
from probe38 import load
from speed import select_active,sync,cache_bytes
from statistics import median
import math
now=time.perf_counter

def combine(a,b):
    if isinstance(a,tuple):return tuple(torch.cat((x,y)) for x,y in zip(a,b,strict=True))
    for key,v in b.items():
        u=a[key]
        if isinstance(v,dict):
            if 'kv' in v:
                w=max(u['mask'].size(1),v['mask'].size(1))
                for entry in (u,v):
                    left=w-entry['mask'].size(1)
                    entry['mask']=F.pad(entry['mask'],(left,0))
                    entry['kv']=tuple(F.pad(t,(0,0,left,0)) for t in entry['kv'])
            combine(u,v)
        elif isinstance(v,tuple):a[key]=combine(u,v)
        else:a[key]=torch.cat((u,v))
    return a

def quantiles(values):
    data=sorted(values)
    return [data[math.ceil(p*len(data))-1] for p in [.5,.95,.99,1.]]

def peak(m):return torch.cuda.max_memory_allocated() if m.emb.weight.is_cuda else None

@torch.inference_mode()
def fixed(m,prompts,g):
    if m.emb.weight.is_cuda:torch.cuda.reset_peak_memory_stats()
    sync(m)
    start=now()
    z,st=prefill(m,prompts,g)
    t=z.argmax(-1)
    sync(m)
    mid=now()
    times=[]
    for j in range(48):
        z,st=step(m,t,st,g)
        t=z.argmax(-1)
        sync(m)
        times.append(now())
    return dict(prefill_ms=(mid-start)*1000,tps=len(prompts)*48/(times[-1]-mid),
                step_ms=[1000*(b-a) for a,b in zip([mid]+times[:-1],times)],
                state_bytes=cache_bytes(st)//len(prompts),peak=peak(m))

@torch.inference_mode()
def serve(m,c,requests,g,batch=128):
    if m.emb.weight.is_cuda:torch.cuda.reset_peak_memory_stats()
    active=[]
    results=[None]*len(requests)
    i=0
    pre=0.
    sync(m)
    start=now()
    while active or i<len(requests):
        if i<len(requests) and len(active)<batch:
            t=now()
            n=min(batch-len(active),len(requests)-i)
            new,extra=prefill(m,[c.prompt(r) for r in requests[i:i+n]],g)
            if active:z,st=torch.cat((z,new)),combine(st,extra)
            else:z,st=new,extra
            active.extend(dict(index=j,arrival=t-start,id=requests[j]['id'],tokens=[]) for j in range(i,i+n))
            i+=n
            sync(m)
            pre+=now()-t
        token=z.argmax(1)
        ids=token.tolist()
        stamp=now()-start
        keep=[]
        for j,(r,w) in enumerate(zip(active,ids,strict=True)):
            if not r['tokens']:r['ttft']=stamp-r['arrival']
            r['tokens'].append(w)
            if w==4 or len(r['tokens'])==128:
                ix=r['index']
                sig=requests[ix]['sig']
                r['eos']=w==4
                r['code']=sig+'\n'+c.decode(r['tokens'][:-1] if w==4 else r['tokens'],sig)
                r['finish']=now()-start
                results[ix]=r
            else:keep.append(j)
        if not keep:
            active=[]
            continue
        if len(keep)!=len(active):
            if isinstance(st,tuple):st=tuple(x[keep] for x in st)
            else:select_active(st,keep)
            active=[active[j] for j in keep]
            token=token[keep]
        z,st=step(m,token,st,g)
    sync(m)
    elapsed=now()-start
    return dict(seconds=elapsed,answers=results,prefill=pre,peak=peak(m))

def bench(folder,device,dest,quick=False):
    m=load(folder,device)
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        assert 'V100' in torch.cuda.get_device_name()
    c=codec('data')
    g=gain(m.arm,1.) if m.arm.startswith('C') else 0.
    req=suite('novel34')
    assert len(req)==128
    prompts=[c.prompt(r) for r in req]
    out=dict(arm=m.arm,model=sha(folder/'end.pt'),suite=sha(V.parent/'V3.5/received/M/novel34.jsonl'),
             device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',fixed={},mixed={})
    for n in ([1,32] if quick else [1,32,128]):
        short=[t[:18]+t[-8:] for t in prompts[:n]]
        assert all(len(t)==26 for t in short)
        for _ in range(2):fixed(m,short,g)
        trials=[fixed(m,short,g) for _ in range(2 if quick else 6)]
        out['fixed'][n]=dict(raw=trials,step_quantiles=quantiles([x for t in trials for x in t['step_ms']]),
                            tps=median(t['tps'] for t in trials),prefill_ms=median(t['prefill_ms'] for t in trials))
    serve(m,c,req[:8],g)
    for count in ([128] if quick else [128,2048]):
        ids=list(range(128))*(count//128)
        if count>128:random.Random(3882).shuffle(ids)
        rec=serve(m,c,[req[j] for j in ids],g)
        rec.update(order=ids,order_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        out['mixed'][count]=rec
    assert not dest.exists()
    dump(dest,out)
if __name__=='__main__':bench(P(sys.argv[1]),sys.argv[2],P(sys.argv[3]),'--quick' in sys.argv)
