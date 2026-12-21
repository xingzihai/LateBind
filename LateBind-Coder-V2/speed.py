"""Local in-process measurements, alternating model order, one inference worker.
Fixed length measures decode only. Concurrent requests include prefill and end at EOS.
"""
from infer import *
from dataset import rows,save
import asyncio,time,statistics,platform,os,math,random,gc
now=time.perf_counter
def sync(m):
    if m.emb.weight.is_cuda:torch.cuda.synchronize()
def cache_bytes(cache):
    # Logical sizes, not allocator RSS.
    if isinstance(cache,dict):return sum(cache_bytes(v) for v in cache.values())
    if isinstance(cache,(tuple,list)):return sum(cache_bytes(v) for v in cache)
    if isinstance(cache,torch.Tensor):return cache.numel()*cache.element_size()
    return 0
@torch.inference_mode()
def fixed(m,x,steps):
    sync(m);t=now()
    logits,cache=prefill(m,x)
    token=logits.argmax(-1)
    sync(m);a=now()
    for _ in range(steps):
        token=m.stream(token,cache).argmax(1)
    sync(m);end=now()
    return dict(prefill_ms=(a-t)*1000,ms_per_step=(end-a)*1000/steps,
        tps=len(x)*steps/(end-a),seconds=end-a,cache_bytes_per_session=cache_bytes(cache)//len(x))
def select_active(state,keep):
    for key in list(state):
        obj=state[key]
        if isinstance(obj,dict):select_active(obj,keep)
        elif isinstance(obj,tuple):state[key]=tuple(x[keep] for x in obj)
        elif isinstance(obj,torch.Tensor):state[key]=obj[keep]
async def wave(m,prompts,codec,limit):
    """Simultaneous clients; queue, single batch, separate EOS and completion timestamps."""
    q=asyncio.Queue()
    event=asyncio.Event()
    async def client(pair):
        await event.wait()
        reply=asyncio.get_running_loop().create_future()
        q.put_nowait((pair,reply))
        return await reply
    clients=[asyncio.create_task(client(item)) for item in prompts]
    await asyncio.sleep(0)
    sync(m);begin=now();event.set()
    pending=[await q.get() for _ in clients]
    futures=[item[1] for item in pending]
    with torch.inference_mode():
        x=torch.tensor([codec.prompt(item[0]) for item in pending],device=m.emb.weight.device)
        logits,state=prefill(m,x)
        out=[[] for _ in futures]
        for j in range(limit):
            token=logits.argmax(1)
            ids=token.tolist()
            if j==0:first=now()-begin
            keep=[]
            for i,v in enumerate(ids):
                if v!=4:out[i].append(v)
                if v==4 or j+1==limit:
                    body=codec.dec(out[i])
                    futures[i].set_result(dict(ms=(now()-begin)*1000,count=len(out[i]),eos=v==4,body=body))
                else:keep.append(i)
            if not keep:break
            if len(keep)!=len(futures):
                futures=[futures[i] for i in keep];out=[out[i] for i in keep]
                select_active(state,keep);token=token[keep]
            logits=m.stream(token,state)
    done=await asyncio.gather(*clients)
    end=now()
    return dict(n=len(clients),seconds=end-begin,request_s=len(clients)/(end-begin),
        ttft_ms=1000*first,latencies=[v['ms'] for v in done],tokens=sum(v['count'] for v in done),
        eos=sum(v['eos'] for v in done),bodies=[v['body'] for v in done])
def summarize(runs):
    out={}
    for r in runs:
        x=out.setdefault(str(r['n']),{}).setdefault(r['name'],dict(fixed=[],wave=[]))
        x['fixed'].append(r['fixed']);x['wave'].append(r['wave'])
    med=statistics.median
    for ns,ms in out.items():
        for name,g in ms.items():
            d=g['fixed'];w=g['wave']
            times=sorted(t for r in w for t in r['latencies'])
            total=sum(r['n'] for r in w)
            ms[name]=dict(tps=med([r['tps'] for r in d]),tps_all=[round(r['tps'],1) for r in d],
                ms_per_step=med([r['ms_per_step'] for r in d]),cache_KiB=d[0]['cache_bytes_per_session']/1024,
                request_s=med([r['request_s'] for r in w]),ttft=med([r['ttft_ms'] for r in w]),p50=med(times),
                p95=times[math.ceil(.95*len(times))-1],avg_tokens=sum(r['tokens'] for r in w)/total,
                eos=sum(r['eos'] for r in w),total=total)
    return out
async def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--threads',type=int,default=3);ap.add_argument('--device',default='cpu')
    ap.add_argument('--weights',default='run');ap.add_argument('--out',default='results')
    ap.add_argument('--reps',type=int,default=6);ap.add_argument('--steps',type=int,default=48)
    ap.add_argument('--levels',type=int,nargs='+',default=[1,8,32,128]);a=ap.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    root=Path(a.out);root.mkdir(exist_ok=True)
    nets={k:load(k,Path(a.weights)/(k+'.pt'),a.device) for k in ['late','transformer']}
    c=Codec()
    pool=[r for r in rows('train') if len(c.prompt(r))==26 and r['group'] in ('list','sum','loop')]
    rng=random.Random(182);rng.shuffle(pool)
    meta=dict(options=vars(a),python=platform.python_version(),torch=torch.__version__,
              cpu=next((l.split(':',1)[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),
              gpu=torch.cuda.get_device_name() if a.device.startswith('cuda') else None)
    save(root/'device.json',meta)
    results=[];gc.collect()
    for n in a.levels:
        samples=pool[:n];assert len(samples)==n
        x=torch.tensor([c.prompt(r) for r in samples],device=a.device)
        for k,m in nets.items():
            fixed(m,x,a.steps)
            await wave(m,samples,c,72)
        for rep in range(a.reps):
            samples=pool[(1+rep)*n:(rep+2)*n];assert len(samples)==n
            x=torch.tensor([c.prompt(r) for r in samples],device=a.device)
            for k in (['late','transformer'] if rep%2==0 else ['transformer','late']):
                m=nets[k]
                d=fixed(m,x,a.steps)
                w=await wave(m,samples,c,72)
                results.append(dict(n=n,name=k,rep=rep,fixed=d,wave=w,prompt_ids=[r['id'] for r in samples]))
        save(root/'times.json',results);s=summarize(results);save(root/'speed.json',s)
        print(n,s[str(n)],flush=True)
if __name__=='__main__':asyncio.run(main())
