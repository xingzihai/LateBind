"""In-process synchronized arrivals. Timing includes argument lookup and detokenization."""
import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
import time

import torch

from evaluate34 import load,rows
from binding32 import codec
from pair import kinds,sha
from speed import select_active,sync,fixed,summarize
from infer import prefill

now=time.perf_counter


async def wave(m,samples,c,limit,*,record=False,mixed=False):
    event=asyncio.Event()
    queue=asyncio.Queue()
    async def client(r):
        await event.wait()
        reply=asyncio.get_running_loop().create_future()
        queue.put_nowait((r,reply))
        return await reply
    clients=[asyncio.create_task(client(r)) for r in samples]
    await asyncio.sleep(0)
    sync(m)
    start=now()
    event.set()
    active=[await queue.get() for _ in clients]
    with torch.inference_mode():
        ids_in=[c.prompt(r) for r,_ in active]
        if mixed:
            from ragged34 import prefill_many,step_many
            logits,state=prefill_many(m,ids_in)
        else:
            x=torch.tensor(ids_in,device=m.emb.weight.device)
            logits,state=prefill(m,x)
        output=[[] for _ in active]
        for j in range(limit):
            token=logits.argmax(1)
            ids=token.tolist()
            if j==0:
                first=now()-start
            keep=[]
            for i,v in enumerate(ids):
                if v!=4:
                    output[i].append(v)
                if v==4 or j+1==limit:
                    r,reply=active[i]
                    body=c.decode(output[i],r['sig'])
                    reply.set_result(dict(ms=(now()-start)*1000,eos=v==4,body=body,tokens=output[i],id=r['id']))
                else:
                    keep.append(i)
            if not keep:
                break
            if len(keep)!=len(active):
                select_active(state,keep)
                token=token[keep]
                output=[output[i] for i in keep]
                active=[active[i] for i in keep]
            logits=step_many(m,token,state) if mixed else m.stream(token,state)
    done=await asyncio.gather(*clients)
    elapsed=now()-start
    assert [r['id'] for r in done]==[r['id'] for r in samples]
    result=dict(n=len(samples),seconds=elapsed,request_s=len(samples)/elapsed,ttft_ms=first*1000,
        latencies=[r['ms'] for r in done],tokens=sum(len(r['tokens']) for r in done),
        eos=sum(r['eos'] for r in done),prompt_ids=[r['id'] for r in done])
    if record:
        result['answers']=[dict(code=r['sig']+'\n'+v['body'],tokens=v['tokens'],eos=v['eos'])
                           for r,v in zip(samples,done,strict=True)]
    return result


def save(path,obj):
    path.write_text(json.dumps(obj,indent=1))


async def run(root):
    c=codec(root/'data')
    nets={k:load(root/'long',k) for k in kinds}
    out=root/'speed32'
    out.mkdir(exist_ok=False)
    traffic=root/'traffic32.jsonl'
    assert sha(traffic)==json.loads(Path(__file__).with_name('protocol34.json').read_text())['suite']['traffic32']
    fresh=rows(traffic)
    assert len(fresh)==128 and {len(c.prompt(r)) for r in fresh}=={33}
    pool=[r for r in rows(Path('runs/r1-v1/control/train.jsonl')) if r['group'] in
          ('list','sum','loop') and len(c.prompt(r))==26]
    random.Random(182).shuffle(pool)
    save(out/'config.json',dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),precision='FP32',
         suite=sha(traffic),training_vocab=sha(root/'data/vocab.json'),speed_code=sha(Path(__file__))))
    runs=[]
    for n in [1,8,32,128]:
        prompts=pool[:n]
        for net in nets.values():
            fixed(net,torch.tensor([c.prompt(r) for r in prompts],device='cuda'),48)
            await wave(net,prompts,c,72)
        for rep in range(6):
            prompts=pool[(rep+1)*n:(rep+2)*n]
            assert len(prompts)==n
            x=torch.tensor([c.prompt(r) for r in prompts],device='cuda')
            for k in (kinds if rep%2==0 else kinds[::-1]):
                torch.cuda.reset_peak_memory_stats()
                base=torch.cuda.memory_allocated()
                f=fixed(nets[k],x,48)
                w=await wave(nets[k],prompts,c,72)
                runs.append(dict(n=n,name=k,rep=rep,fixed=f,wave=w,
                                 extra_MiB=(torch.cuda.max_memory_allocated()-base)/2**20))
        save(out/'times.json',runs)
        report=summarize(runs)
        for size,block in report.items():
            for name,stats in block.items():
                selected=[r for r in runs if str(r['n'])==size and r['name']==name]
                lat=sorted(t for r in selected for t in r['wave']['latencies'])
                stats['p99']=lat[math.ceil(.99*len(lat))-1]
                stats['extra_MiB']=median(r['extra_MiB'] for r in selected)
        save(out/'speed.json',report)
        print(n,[round(report[str(n)][k]['tps']) for k in kinds],flush=True)
    timed=[]
    for k in kinds:
        await wave(nets[k],fresh,c,128)
    for rep in range(6):
        for k in (kinds if rep%2==0 else kinds[::-1]):
            result=await wave(nets[k],fresh,c,128,record=True)
            timed.append(dict(name=k,rep=rep,**result))
    save(out/'traffic.json',timed)
    # Supplemental heterogeneous test, separate from the locked equal-length protocol.
    varying=rows(root/'novel34.jsonl')
    assert len(varying)==128
    assert sha(root/'novel34.jsonl')==json.loads(Path(__file__).with_name('protocol34.json').read_text())['suite']['novel34']
    ragged=[]
    for k in kinds:
        await wave(nets[k],varying,c,128,mixed=True)
    for rep in range(6):
        for k in (kinds if rep%2==0 else kinds[::-1]):
            result=await wave(nets[k],varying,c,128,record=True,mixed=True)
            ragged.append(dict(name=k,rep=rep,**result))
    save(out/'mixed.json',ragged)
    long={}
    tail=[2]+c.encode('def solve(nums):',('nums',))+[3]
    motif=c.encode('Return the sum of squares for elements of nums that are positive. ',('nums',))
    for length in [128,512,1024,2000]:
        x=torch.tensor([[1]+(motif*length)[:length-len(tail)-1]+tail],device='cuda')
        long[length]={k:[] for k in kinds}
        for rep in range(-2,6):
            for k in (kinds if rep%2==0 else kinds[::-1]):
                torch.cuda.reset_peak_memory_stats()
                base=torch.cuda.memory_allocated()
                r=fixed(nets[k],x,48)
                r['extra_MiB']=(torch.cuda.max_memory_allocated()-base)/2**20
                if rep>=0:
                    long[length][k].append(r)
        save(out/'lengths.json',long)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    asyncio.run(run(a.root))
