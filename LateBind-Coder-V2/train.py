"""Paired training or short throwaway calibration. Does not provision compute."""
import argparse,torch,os,time,math,hashlib,json,random
from pathlib import Path
from dataset import Codec,rows,save
from model import Model,N_PARAMS
import torch.nn.functional as F
from collections import defaultdict
kinds=('late','transformer')
def batches(seed,budget):
    c=Codec()
    pools={s:defaultdict(list) for s in ['oci','mbpp','mix']}
    for r in rows('train'):
        source={'oci':'oci','mbpp-train':'mbpp'}.get(r['group'],'mix')
        ids,p=c.pair(r)
        pools[source][((len(ids)-2)//16+1)*16].append((ids,p))
    binned={}
    for source,d in pools.items():
        ends=list(d)
        weights=[len(d[k])*k for k in ends]
        binned[source]=(ends,weights)
    def batch(i):
        source=('oci','mix','oci','mbpp','oci','mix','oci','mix')[i%8]
        g=random.Random(seed+1000003*i)
        span=g.choices(*binned[source])[0]
        samples=g.choices(pools[source][span],k=max(1,budget//span))
        x=torch.tensor([s+[0]*(span+1-len(s)) for s,_ in samples],dtype=torch.long)
        y=x[:,1:].clone()
        y[torch.arange(span)[None,:]<torch.tensor([p-1 for s,p in samples])[:,None]]=-100
        y[y==0]=-100
        return source,x[:,:-1].contiguous(),y
    return batch
def build(seed,device):
    models={};opt={}
    for k in kinds:
        torch.manual_seed(seed)
        m=Model(k).to(device)
        models[k]=m
        opt[k]=torch.optim.AdamW(m.parameters(),lr=.0005,betas=(.9,.95),weight_decay=.05,fused=True)
    return models,opt
def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['bench','train'])
    p.add_argument('--device',choices=['cpu','cuda'],required=True)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--seed',type=int,default=2702)
    p.add_argument('--tokens',type=int,default=1000000,help='non-padding input tokens per model')
    p.add_argument('--batch-tokens',type=int,default=2048,help='approx. padded input positions per update')
    p.add_argument('--steps',type=int,default=16,help='timed updates in bench mode only')
    p.add_argument('--save-every',type=int,default=250)
    p.add_argument('--lr',type=float,default=.00065)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--precision',choices=['auto','fp32','bf16'],default='auto')
    a=p.parse_args();cuda=a.device=='cuda'
    if cuda and not torch.cuda.is_available():p.error('No CUDA GPU available. No automatic CPU fallback.')
    if a.resume and a.mode!='train':p.error('resume requires train')
    if min(a.steps,a.save_every,a.threads,a.tokens)<1 or a.batch_tokens<320:p.error('invalid budget')
    if cuda:torch.backends.cuda.matmul.allow_tf32=False
    amp=(a.precision=='auto' and cuda and torch.cuda.is_bf16_supported()) or a.precision=='bf16'
    if amp and cuda and not torch.cuda.is_bf16_supported():p.error('BF16 not supported')
    if a.out.exists() and any(a.out.iterdir()) and not a.resume:p.error('Choose a new output directory or use --resume')
    a.out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(a.threads)
    opts=dict(vars(a),out=str(a.out),actual_bf16=amp,torch=str(torch.__version__),params=N_PARAMS,
              hardware=torch.cuda.get_device_name() if cuda else 'CPU',
              data_id=hashlib.sha256(Path('data.sha256').read_bytes()).hexdigest())
    print(opts,flush=True)
    models,ops=build(a.seed,a.device);get=batches(a.seed,a.batch_tokens)
    probe=a.mode=='bench';ck=a.out/'pair.pt'
    i=seen=answers=0
    if a.resume:
        old=torch.load(ck,map_location='cpu',weights_only=True)
        for key in ['seed','batch_tokens','tokens','lr','data_id']:
            if opts[key]!=old['options'][key]:raise ValueError('Incompatible run '+key)
        for k in kinds:
            models[k].load_state_dict(old[k]);ops[k].load_state_dict(old[k+'-opt'])
        i=old['i'];seen=old['seen'];answers=old['answers'];del old
    save(a.out/'settings.json',opts)
    log=open(a.out/'steps.jsonl','a' if a.resume else 'w')
    elapsed=0;measured=0;timing={k:0 for k in kinds}
    warm=3 if probe else 0
    start=time.perf_counter()
    while (i<warm+a.steps if probe else seen<a.tokens):
        tic=time.perf_counter()
        source,x,y=get(i-warm if probe else i)
        n=int((x!=0).sum());nt=int((y!=-100).sum())
        if not probe or i>=warm:seen+=n;answers+=nt
        x=x.to(a.device);y=y.to(a.device)
        progress=min(1,seen/a.tokens)
        lr=a.lr if probe else a.lr*min(1,progress/.04)*(.12+.88*math.cos(math.pi/2*max(0,(progress-.04)/.96))**2)
        result={'step':i+1-warm,'source':source,'nonpad':n,'padded':x.numel(),'seen':seen,'answers':answers,'lr':lr}
        for k in (kinds if (i-warm)%2==0 else kinds[::-1]):
            m=models[k];op=ops[k];op.param_groups[0]['lr']=lr
            ts=time.perf_counter()
            op.zero_grad(set_to_none=True)
            with torch.autocast(a.device,enabled=amp,dtype=torch.bfloat16):
                l=F.cross_entropy(m(x).flatten(0,1),y.flatten())
            l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            op.step()
            loss=l.detach().item()
            if not math.isfinite(loss):raise ValueError('Nonfinite loss')
            if cuda:torch.cuda.synchronize()
            result[k]=loss
            if i>=warm:timing[k]+=time.perf_counter()-ts
        if i>=warm:
            elapsed+=time.perf_counter()-tic;measured+=n
            result['elapsed_s']=elapsed
            print(json.dumps(result),file=log,flush=True)
        i+=1
        if i%50==0 or i==warm+1:print(result,flush=True)
        if not probe and (i%a.save_every==0 or seen>=a.tokens):
            payload=dict(i=i,seen=seen,answers=answers,options=opts)
            for k in kinds:
                payload[k]=models[k].state_dict();payload[k+'-opt']=ops[k].state_dict()
            tmp=ck.with_suffix('.tmp')
            torch.save(payload,tmp);tmp.replace(ck)
            print('checkpoint',i,seen,flush=True)
    if not probe:
        for k in kinds:torch.save(models[k].state_dict(),a.out/(k+'.pt'))
    report=dict(mode=a.mode,seen=seen,measured=measured,supervised=answers,steps=i-warm,
                pair_seconds=elapsed,seconds_per_model=timing,wall_in_loop=time.perf_counter()-start,
                pair_progress_tokens_s=measured/elapsed if elapsed else None,
                peak_cuda_MiB=round(torch.cuda.max_memory_allocated()/2**20,1) if cuda else None)
    if probe:report['estimated_hours_for_both']={str(s):round(s*elapsed/measured/3600,3) for s in [1000000,5000000,50000000,100000000]}
    save(a.out/'summary.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
