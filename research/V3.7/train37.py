import argparse,fcntl,time
from common import *
from models37 import *
from graph37 import GraphPair
from stream37 import stream
from pair import atomic,build,schedule
from train36 import setup
from compare_runs import steps

def fit(phase,seed,out,tokens,stop=None):
    setup()
    get,stats=stream(P('data'),seed,phase,P('train.jsonl'))
    kinds=ARMS[phase]
    options=dict(phase=phase,seed=seed,arms=kinds,shuffle=stats,params=7137920,tokens=tokens,
                 pack=sha('data/manifest.json'),scope=sha('train.jsonl') if phase=='mix' else None,
                 precision='amp',lr=.00065,aux=.2,version=.2,torch=str(torch.__version__),
                 hardware=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                 code={p.name:sha(p) for p in [HERE/(s+'.py') for s in ['train37','models37','stream37','common','graph37']]+
                       [SRC/(s+'.py') for s in ['plan34','labels34','pair','train36','binding32']]+
                       [SRC.parent/'LateBind-Coder-V2'/s for s in ('model.py','train.py')]})
    original,base_opt=build(seed,'cuda')
    nets={};opt={}
    for k in kinds:
        m=make(k).cuda()
        t='late' if m.late else 'transformer'
        m.load_state_dict(original[t].state_dict())
        assert sum(p.numel() for p in m.parameters() if p.requires_grad)==7137920
        defaults=base_opt[t].defaults
        nets[k]=m
        opt[k]=torch.optim.AdamW(m.parameters(),**{s:defaults[s] for s in ('lr','betas','weight_decay','fused')})
        assert opt[k].defaults==defaults
    del original,base_opt
    i=seen=answers=new=0
    elapsed=0.
    ck=out/'pair.pt'
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        assert state['options']==options
        for k in kinds:
            nets[k].load_state_dict(state[k])
            opt[k].load_state_dict(state[k+'-opt'])
        i,seen,answers,new,elapsed=(state[x] for x in ('i','seen','answers','new','elapsed'))
        del state
    else:
        assert not (out/'settings.json').exists()
        dump(out/'settings.json',options)
    graph=GraphPair(nets,opt,shared=True,backward_fn=mixed)
    before_step={k:m.emb.weight.detach().clone() for k,m in nets.items()}
    with (out/f'steps-{i:06}-{time.time_ns()}.jsonl').open('x') as log:
        while seen<tokens:
            start=time.perf_counter()
            source,x,y,target,ids=get(i,seen,new)
            before=seen
            seen+=int(x.count_nonzero())
            answers+=int((y!=-100).sum())
            if source=='scope':new+=seen-before
            batch=hashlib.sha256(json.dumps([x.tolist(),y.tolist(),target[:,:8].tolist()],separators=(',',':')).encode()).hexdigest()
            lr=schedule(.00065,seen,tokens)
            stats=graph.step(F.pad(x,(0,target.size(1))).cuda(),torch.cat((y,target),1).cuda(),
                             kinds if i%2==0 else kinds[::-1],lr)
            torch.cuda.synchronize()
            elapsed+=time.perf_counter()-start
            i+=1
            row=dict(step=i,seen=seen,new=new,answers=answers,source=source,batch_id=batch,lr=lr,
                     n=len(ids),padded=x.numel(),elapsed_s=elapsed,fallback=graph.fallback,**stats)
            if source=='scope':row.update(ids=ids,noise_ones=int(target[:,-1].sum()))
            if i==1:
                row['first_delta']={k:(m.emb.weight.detach()-before_step[k]).norm().item() for k,m in nets.items()}
                assert min(row['first_delta'].values())>0
            print(json.dumps(row,separators=(',',':')),file=log,flush=True)
            snap=before//20000000!=seen//20000000 or seen>=tokens
            if i==1 or i%500==0 or snap:print(i,seen,new,round(seen/elapsed),stats,flush=True)
            if snap or i%1000==0 or i==stop:
                state=dict(options=options,i=i,seen=seen,new=new,answers=answers,elapsed=elapsed)
                for k in kinds:
                    state[k]=nets[k].state_dict()
                    state[k+'-opt']=opt[k].state_dict()
                if snap:atomic(dict(seen=seen,**{k:state[k] for k in kinds}),out/f'snapshot-{seen}.pt')
                atomic(state,ck)
                if i==stop and seen<tokens:return
    for k,m in nets.items():atomic(m.state_dict(),out/(k+'.pt'))
    dump(out/'summary.json',dict(steps=i,seen=seen,scope=new,answers=answers,seconds=elapsed,
         peak_MiB=torch.cuda.max_memory_allocated()/2**20,fallback=graph.fallback,
         sha256={p.name:sha(p) for p in sorted(out.glob('*.pt'))}))

if __name__=='__main__':
    phase,seed,out,tokens,*pause=sys.argv[1:]
    out=P(out);out.mkdir(exist_ok=True,parents=True)
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (out/'summary.json').exists()
        fit(phase,int(seed),out,int(tokens),*(map(int,pause)))
