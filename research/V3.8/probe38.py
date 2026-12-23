"""Measure the M path after GO. Free generation and forced prefix remain separate."""
from run38 import *
MODES=('normal','clone','off','swap','reverse')

def narrow():
    return [r for i,r in enumerate(suite('train')[:256]) if i%8<2]

def load(folder,device):
    meta=read(folder/'summary.json')
    cfg=meta.get('cfg',meta)
    assert sha(folder/'end.pt')==(meta['hashes']['end.pt'] if 'hashes' in meta else meta['sha256'])
    m=make(cfg['arm'],cfg.get('seed',3800),device)
    m.load_state_dict(torch.load(folder/'end.pt',map_location='cpu',weights_only=True))
    return m.eval()

@torch.inference_mode()
def forced(m,c,group,g):
    pairs=[c.pair(r) for r in group]
    prompts=[t[:p] for t,p in pairs]
    targets=[t[p:] for t,p in pairs]
    mismatch=lambda x,y:[j for j,(a,b) in enumerate(zip(x,y,strict=True)) if a!=b]
    position=[mismatch(t,targets[i^1])[0] for i,t in enumerate(targets)]
    address=[mismatch(t,prompts[i^1]) for i,t in enumerate(prompts)]
    assert all(len(a)==2 for a in address)
    tr={}
    _,st=prefill(m,prompts,g,trace=tr)
    device=m.emb.weight.device
    x=torch.tensor([t[:p]+[0]*(max(position)-p) for t,p in zip(targets,position)],device=device)
    last=torch.tensor(position,device=device)-1
    correct=torch.tensor([t[p] for t,p in zip(targets,position)],device=device)
    assert int(last.min())>=0
    results=[dict(id=r['id'],target=t,index=p) for r,t,p in zip(group,correct.tolist(),position)]
    base=None
    for mode in MODES:
        trace={}
        z,_=m(x,g,change(st,mode),last=last,off=mode=='off',trace=trace)
        if mode=='normal':base=z
        if mode=='clone':assert torch.equal(z,base)
        score=torch.stack((z.argmax(-1),z.gather(1,correct[:,None])[:,0]-z.gather(1,correct[:,None].view(-1,2).flip(1).reshape(-1,1))[:,0]),1)
        for i,(top,margin) in enumerate(score.tolist()):
            results[i][mode]=dict(top=int(top),margin=margin,ok=top==results[i]['target'])
        if mode!='normal':continue
        for i,(r,a) in enumerate(zip(results,address)):
            j=position[i]-1
            q=trace['q'][i,j]
            keys=tr['k'][i,a]
            r.update(prompt_positions=a,key_norm=keys.norm(dim=1).tolist(),query_norm=q.norm().item(),
                     key_query=(keys@q).tolist(),energy=st[-1][i].square().sum().item(),
                     ratio=(trace['residual'][i,j].norm()/trace['h'][i,j].norm()).item(),
                     gates={name:tr[name][i,:len(prompts[i])].tolist() for name in ['a','b','r']})
    return results

def probe(folder,device,out,labels):
    m=load(folder,device)
    assert m.arm.startswith('C')
    c=codec('data')
    g=gain(m.arm,1.)
    out.mkdir(parents=True,exist_ok=False)
    for label in labels:
        tasks=narrow() if label=='narrow' else suite(label)
        assert label in ('dev','narrow')
        for mode in MODES:
            preds=generate(m,c,tasks,g,mode)
            if mode=='normal':base=preds
            if mode=='clone':assert preds==base
            write(out/f'{label}-{mode}.jsonl',preds)
            print(label,mode,sum(r['eos'] for r in preds),flush=True)
        write(out/f'{label}-forced.jsonl',(r for i in range(0,len(tasks),64)
               for r in forced(m,c,tasks[i:i+64],g)))

def operator():
    # Two orthogonal addresses. Read-only queries use beta=0 and alpha=1.
    code=torch.eye(64,dtype=torch.double)
    k=code[[0,1,0,1,0,0,1]][None]
    q=code[[0,1,0,1,0,0,1]][None]
    v=torch.eye(128,dtype=torch.double)[[0,1,0,1,2,0,1]][None]
    a=torch.ones(1,7,dtype=torch.double)
    b=a.new_tensor([[1,1,0,0,1,0,0]])
    M=a.new_zeros(1,128,64)
    results=[]
    for g in (0.,2.):
        y,_=memory(phi(k,g),phi(q,g),v,a,b,M,3)
        before=y[0,2:4].argmax(-1).tolist()
        after=y[0,5:].argmax(-1).tolist()
        assert before==[0,1] and after==[2,1] and y[0,5,0]==0
        results.append(dict(g=g,before=before,after=after,old_component=y[0,5,0].item(),
            other_loss=(y[0,3]-y[0,6]).norm().item()))
    dump('operator.json',results)
if __name__=='__main__':
    if sys.argv[1]=='operator':operator()
    else:probe(P(sys.argv[1]),sys.argv[2],P(sys.argv[3]),sys.argv[4:])
