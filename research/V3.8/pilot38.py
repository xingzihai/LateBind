"""Non-formal overfit check. One paired form from each of 32 training mothers."""
from run38 import *

def fit(k,dev,n,batch,out):
    c=codec('data')
    tasks=[r for i,r in enumerate(suite('train')[:256]) if i%8<2]
    m=make(k,3800,dev)
    opt=optimizer(m)
    data=[c.pair(r) for r in tasks]
    batches=[tuple(v.to(dev) for v in pack(data[i:i+batch])) for i in range(0,len(data),batch)]
    total=sum(int(x.count_nonzero()) for x,y in batches)*n//len(batches)
    seen=0
    folder=P(out)/k
    folder.mkdir(exist_ok=True,parents=True)
    assert not (folder/'summary.json').exists()
    resume=folder/'resume.pt'
    first=0
    prior=0.
    stats=[]
    if resume.exists():
        d=torch.load(resume,map_location='cpu',weights_only=True)
        assert d['args']==(k,dev,n,batch)
        first,seen,stats,prior=d['first'],d['seen'],d['stats'],d['seconds']
        m.load_state_dict(d['weights'])
        opt.load_state_dict(d['optimizer'])
        del d
    start=time.monotonic()
    with (folder/f'steps-{first:06}-{time.time_ns()}.jsonl').open('x') as log:
        for j in range(first,n):
            x,y=batches[j%len(batches)]
            g=gain(k,seen/total) if k.startswith('C') else 0.
            seen+=int(x.count_nonzero())
            lr=schedule(.00065,seen,total)
            t=time.monotonic()
            ce,gn=update(m,opt,x,y,lr,g)
            seconds=time.monotonic()-t
            mrow=dict(step=j+1,seen=seen,ce=ce,grad=gn,g=g,lr=lr,seconds=seconds)
            if j==0:
                mrow['active']=sum(p.numel() for p in m.parameters() if p.grad is not None and p.grad.norm()>0)
                assert mrow['active']==sum(p.numel() for p in m.parameters())
                if k.startswith('C'):mrow['gate_norms']=m.ctrl.weight.grad.norm(dim=1).tolist()
            print(json.dumps(mrow),file=log,flush=True)
            if j==0 or (j+1)%50==0:print(k,mrow,flush=True)
            if (j+1) in (n//2,n):
                m.eval()
                preds=generate(m,c,tasks,g)
                write(folder/f'gen-{j+1}.jsonl',preds)
                stats.append(dict(step=j+1,eos=sum(r['eos'] for r in preds),exact=sum(r['tokens']==t[p:] for r,(t,p) in zip(preds,data))))
                print(stats[-1],flush=True)
                m.train()
            if (j+1)%50==0 or j+1==n:
                atomic(dict(args=(k,dev,n,batch),first=j+1,seen=seen,stats=stats,seconds=prior+time.monotonic()-start,
                            weights=m.state_dict(),optimizer=opt.state_dict()),resume)
    seconds=prior+time.monotonic()-start
    atomic(m.state_dict(),folder/'end.pt')
    dump(folder/'summary.json',dict(arm=k,device=dev,steps=n,batch=batch,seconds=seconds,stats=stats,seen=seen,sha256=sha(folder/'end.pt')))
if __name__=='__main__':
    dev,n,batch,out,*arms=sys.argv[1:]
    for k in arms:fit(k,dev,int(n),int(batch),out)
