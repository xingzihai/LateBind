"""V3.4 paired training with matched ablations on pilots."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from pair import V2, sha, atomic, schedule, build
from graph_step import GraphPair
from plan34 import PlanModel
from labels34 import N

HERE=Path(__file__).resolve().parent
CYCLE=('oci','mix','phrases','strides','educational','external34','wording','pairs',
       'oci','mix','compose','mbpp','educational','mix','phrases','newdata',
       'oci','mix','educational','strides','external34','mix','phrases','pairs',
       'wording','newdata','parts','compose','oci','external34','educational','phrases')
AUX_WEIGHT=.2


def mixed(net,x,y):
    # Last N positions carry labels between the batch builder and CUDA graph.
    # The models never receive these positions and token counts exclude them.
    prompt=x[:,:-N]
    target,plan=y[:,:-N],y[:,-N:]
    with torch.autocast('cuda', dtype=torch.float16, cache_enabled=False):
        loss=F.cross_entropy(net(prompt).flatten(0,1),target.flatten())
        if isinstance(net,PlanModel) and net.supervise:
            loss=loss+AUX_WEIGHT*F.cross_entropy(net.plan_logits.flatten(0,1),plan.flatten())
    (loss*128.).backward()
    params=tuple(net.parameters())
    torch._foreach_mul_([p.grad for p in params],1/128.)
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=False)
    return torch.stack((loss.detach(), norm.detach()))


def batches(data,seed,budget):
    meta=json.loads((data/'manifest.json').read_text())
    pools={k:defaultdict(list) for k in CYCLE}
    for name in ['parent.jsonl','more.jsonl']:
        assert sha(data/name)==meta['hashes'][name]
        for line in (data/name).open():
            src,p,seq,plan=json.loads(line)
            width=((len(seq)-2)//16+1)*16
            pools[src][width].append((seq,p,plan))
    banks={}
    for key,group in pools.items():
        assert sum(map(len,group.values()))==meta['stats'][key]['rows']
        banks[key]=(list(group),[n*len(g) for n,g in group.items()])
    def get(i):
        src=CYCLE[i%len(CYCLE)]
        rng=random.Random(seed+1000003*i)
        span=rng.choices(*banks[src])[0]
        part=rng.choices(pools[src][span],k=max(1,budget//span))
        ids=torch.tensor([s+[0]*(span+1-len(s)) for s,_,_ in part],dtype=torch.long)
        y=ids[:,1:].clone()
        y[torch.arange(span)[None,:]<torch.tensor([p-1 for _,p,_ in part])[:,None]]=-100
        y[y==0]=-100
        targets=torch.tensor([plan for _,_,plan in part],dtype=torch.long)
        return src,ids[:,:-1].contiguous(),y,targets
    return get


def setup():
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def fit(a):
    setup()
    out=a.out
    kinds=('late','transformer','base','noloss') if a.pilot else ('late','transformer')
    opts=dict(planner=True,pilot=a.pilot,arms=list(kinds),aux_weight=AUX_WEIGHT,seed=a.seed,tokens=a.tokens,interval=a.interval,batch_tokens=a.batch_tokens,lr=.00065,
              precision=a.precision,torch=str(torch.__version__),hardware=torch.cuda.get_device_name(),
              cuda=torch.version.cuda,params=7137920,pack=sha(a.data/'manifest.json'),cycle=list(CYCLE),
              code={p.name:sha(p) for p in (Path(__file__),HERE/'binding32.py',HERE/'graph_step.py',
                    HERE/'pair.py',HERE/'plan34.py',HERE/'labels34.py',V2/'model.py',V2/'train.py')})
    print(opts,flush=True)
    get=batches(a.data,a.seed,a.batch_tokens)
    nets,opt=build(a.seed,'cuda')
    baseline=nets['late']
    defaults=opt['late'].defaults
    if a.pilot:
        nets['base'],opt['base']=baseline,opt['late']
    for k in (('late','noloss') if a.pilot else ('late',)):
        net=PlanModel(supervise=(k=='late')).to('cuda')
        net.load_state_dict(baseline.state_dict(),strict=True)
        nets[k]=net
        opt[k]=torch.optim.AdamW(net.parameters(),**{f:defaults[f] for f in ('lr','betas','weight_decay','fused')})
        assert opt[k].defaults==defaults
    del baseline
    assert all(sum(p.numel() for p in m.parameters() if p.requires_grad)==7137920 for m in nets.values())
    i=seen=answers=0
    elapsed=0.
    ck=out/'pair.pt'
    if a.resume:
        state=torch.load(ck,map_location='cpu',weights_only=True)
        if state['options']!=opts:
            raise ValueError('Environment, protocol, source or data changed')
        for k in kinds:
            nets[k].load_state_dict(state[k])
            opt[k].load_state_dict(state[k+'-opt'])
        i,seen,answers,elapsed=[state[x] for x in ('i','seen','answers','elapsed')]
        del state
    else:
        (out/'settings.json').write_text(json.dumps(opts,indent=2))
    graph=GraphPair(nets,opt,shared=True,backward_fn=mixed)
    with (out/f'steps-{i:06}-{time.time_ns()}.jsonl').open('x') as log:
        while seen<a.tokens:
            start=time.perf_counter()
            source,x,y,targets=get(i)
            before=seen
            seen+=int(x.count_nonzero())
            answers+=int((y!=-100).sum())
            # Both decoders receive the same input and target tensors at every step.
            ids=hashlib.sha256(
                json.dumps([x.tolist(),y.tolist(),targets.tolist()],separators=(',',':')).encode()).hexdigest()
            lr=schedule(opts['lr'],seen,a.tokens)
            stats=graph.step(F.pad(x,(0,N)).cuda(),torch.cat((y,targets),dim=1).cuda(),kinds if i%2==0 else kinds[::-1],lr)
            torch.cuda.synchronize()
            elapsed+=time.perf_counter()-start
            i+=1
            row=dict(step=i,seen=seen,answers=answers,source=source,batch_id=ids,lr=lr,
                     nonpad=seen-before,padded=x.numel(),elapsed_s=elapsed,
                     buckets=len(graph.buffers),fallback=graph.fallback,**stats)
            print(json.dumps(row),file=log,flush=True)
            snap=before//a.interval!=seen//a.interval or seen>=a.tokens
            if i==1 or i%200==0 or snap:
                print(i,seen,round(seen/elapsed),source,stats,'fallback',graph.fallback,flush=True)
            if snap or i%1000==0 or i==a.stop_after:
                state=dict(options=opts,i=i,seen=seen,answers=answers,elapsed=elapsed)
                for k in kinds:
                    state[k]=nets[k].state_dict()
                    state[k+'-opt']=opt[k].state_dict()
                if snap:
                    atomic(dict(seen=seen,**{k:state[k] for k in kinds}),out/f'snapshot-{seen}.pt')
                atomic(state,ck)
                if i==a.stop_after and seen<a.tokens:
                    print('Paused at',i,seen,flush=True)
                    return
    for k in kinds:
        atomic(nets[k].state_dict(),out/(k+'.pt'))
    summary=dict(steps=i,seen=seen,supervised=answers,pair_seconds=elapsed,pair_progress_tokens_s=seen/elapsed,
                 process_peak_MiB=torch.cuda.max_memory_allocated()/2**20,buckets=len(graph.buffers),
                 fallback=graph.fallback,sha256={p.name:sha(p) for p in sorted(out.glob('*.pt'))})
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--tokens',type=int,required=True)
    p.add_argument('--interval',type=int,required=True)
    p.add_argument('--batch-tokens',type=int,default=4096)
    p.add_argument('--precision',choices=['amp'],required=True)
    p.add_argument('--pilot',action='store_true',help='matched no-loss and no-plan ablations')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-after',type=int)
    a=p.parse_args()
    if min(a.interval,a.tokens,a.batch_tokens)<=0:
        p.error('invalid budget')
    if not a.resume:
        a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (a.out/'summary.json').exists():
            raise ValueError('Already finished')
        fit(a)
