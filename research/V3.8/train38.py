"""Single-arm jobs regenerate the identical tensor stream from a common batch index."""
from run38 import *
from collections import defaultdict
import fcntl,os,shutil

def stream(seed,data):
    assert data in ('D0','D1')
    pools=defaultdict(lambda:defaultdict(list))
    def width(t):return ((len(t)-2)//16+1)*16
    for i,(src,p,t,labels) in enumerate(corpus(P('data'))):
        assert len(labels)==8 and t[0]==1 and t[p-1]==3 and t[-1]==4
        pools[src][width(t)].append((t,p,i))
    c=codec('data')
    tasks=suite('train' if data=='D1' else 'D0')
    for i in range(0,len(tasks),2):
        pair=[(*c.pair(tasks[j]),j) for j in (i,i+1)]
        pools['scope'][max(width(t) for t,p,j in pair)].append(pair)
    banks={s:(list(g),[n*len(a) for n,a in g.items()]) for s,g in pools.items()}
    def sample(i,seen,new):
        src='scope' if 5*new<seen else CYCLE[i%len(CYCLE)]
        rng=random.Random(seed+1000003*i)
        span=rng.choices(*banks[src])[0]
        part=rng.choices(pools[src][span],k=4096//span//(2 if src=='scope' else 1))
        if src=='scope':part=[v for pair in part for v in pair]
        x,y=pack([(t,p) for t,p,j in part],span)
        digest=hashlib.sha256(json.dumps([x.tolist(),y.tolist()],separators=(',',':')).encode()).hexdigest()
        return src,x,y,[j for _,_,j in part],digest
    return sample

@torch.inference_mode()
def evaluate(m,dev,g):
    m.eval()
    ce=n=0
    for x,y in dev:
        z=forward(m,x,g)
        ce+=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum').item()
        n+=int((y!=-100).sum())
    m.train()
    return ce/n

def fit(k,seed,data,budget,out,device,stop=0,smoke=False):
    if device=='cuda':
        assert 'V100' in torch.cuda.get_device_name()
        torch.backends.cuda.matmul.allow_tf32=False
    graph=device=='cuda' and os.environ.get('LB38_GRAPH')=='1'
    if graph:
        from graph38 import Replay,configure
        configure()
    formal=seed in (3811,3812,3813)
    if formal:
        assert device=='cuda' and not smoke and budget in (2000000,8000000,40000000)
        gate=read('gate38.json')
        assert graph==gate.get('graph',False)
        assert gate['protocol']==sha(V/'PROTOCOL.md') and gate['approved']
        assert [k,seed,data,budget] in gate['jobs']
        assert not P('seal38.json').exists()
        for name,h in gate['files'].items():assert sha(V/name)==h
    else:assert seed==3800
    cfg=dict(arm=k,seed=seed,data=data,budget=budget,device=device,torch=str(torch.__version__),
        code={s:sha(V/s) for s in ('core38.py','run38.py','train38.py','delta38.py','splits38.json')},
        graph=graph,manifest=sha('data/manifest.json'),precision='fp32',scale=1.,cuda=torch.version.cuda)
    get=stream(seed,data)
    c=codec('data')
    tasks=suite('dev')
    if smoke:tasks=tasks[:8]
    dev=[tuple(u.to(device) for u in pack([c.pair(r) for r in tasks[i:i+16]])) for i in range(0,len(tasks),16)]
    m=make(k,seed,device)
    cfg['params']=sum(p.numel() for p in m.parameters())
    opt=optimizer(m)
    ck=out/'resume.pt'
    def g_at(seen):return gain(k,seen/budget) if k.startswith('C') else 0.
    i=seen=answers=new=0
    seconds=0.
    trajectory=[]
    if ck.exists():
        d=torch.load(ck,map_location='cpu',weights_only=True)
        assert d['cfg']==cfg
        i,seen,new,answers,seconds,trajectory=[d[z] for z in ('i','seen','new','answers','seconds','trajectory')]
        assert g_at(seen)==d['next_g']
        m.load_state_dict(d['weights'])
        opt.load_state_dict(d['optimizer'])
        torch.set_rng_state(d['rng'])
        random.setstate(d['python'])
        if device=='cuda':torch.cuda.set_rng_state(d['cuda_rng'])
        del d
    else:
        assert not (out/'config.json').exists()
        random.seed(seed)
        dump(out/'config.json',cfg)
    if graph:replay=Replay(m,opt)
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    with (out/f'log-{i:06}-{time.time_ns()}.jsonl').open('x') as log:
        while seen<budget:
            if i%100==0:
                assert shutil.disk_usage(out).free>(10 if device=='cuda' else 2)*2**30
            start=time.monotonic()
            src,x,y,ids,digest=get(i,seen,new)
            g=g_at(seen)
            valid=int(x.count_nonzero())
            seen+=valid
            if src=='scope':new+=valid
            answers+=int((y!=-100).sum())
            lr=schedule(.00065,seen,budget)
            if graph:ce,grad=replay(x.to(device),y.to(device),lr,g)
            else:ce,grad=update(m,opt,x.to(device),y.to(device),lr,g)
            elapsed=time.monotonic()-start
            seconds+=elapsed
            i+=1
            row=dict(step=i,source=src,ids=ids,seen=seen,new=new,answers=answers,padded=x.numel(),batch=digest,
                     g=g,lr=lr,ce=ce,grad=grad,seconds=elapsed)
            if i==1 and k.startswith('C'):row['gate_norms']=m.ctrl.weight.grad.norm(dim=1).tolist()
            print(json.dumps(row,separators=(',',':')),file=log,flush=True)
            snap=4*seen//budget>len(trajectory)
            pause=i==stop or P('STOP').exists()
            if snap:
                trajectory.append(dict(step=i,seen=seen,g=g_at(seen),dev_ce=evaluate(m,dev,g_at(seen))))
                print(k,seed,trajectory[-1],flush=True)
            if snap or pause or i%500==0:
                atomic(dict(cfg=cfg,i=i,seen=seen,new=new,answers=answers,seconds=seconds,
                    trajectory=trajectory,weights=m.state_dict(),optimizer=opt.state_dict(),next_g=g_at(seen),
                    rng=torch.get_rng_state(),python=random.getstate(),scale=1.,
                    cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else None),ck)
                if pause and seen<budget:return
    atomic(m.state_dict(),out/'end.pt')
    dump(out/'summary.json',dict(cfg=cfg,steps=i,seen=seen,new=new,answers=answers,seconds=seconds,
         tps=seen/seconds,trajectory=trajectory,peak=torch.cuda.max_memory_allocated() if device=='cuda' else None,
         hashes={name:sha(out/name) for name in ('end.pt','resume.pt')}))

if __name__=='__main__':
    device,k,seed,data,tokens,path,*pause=sys.argv[1:]
    out=P(path)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (out/'summary.json').exists()
        fit(k,int(seed),data,int(tokens),out,device,int(pause[0]) if pause else 0,device=='cpu')
