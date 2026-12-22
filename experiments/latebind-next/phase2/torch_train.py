"""Optional PyTorch CPU/CUDA reference. Uses the same batches, parameters and exact path sums."""
import argparse,math,os,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from mixture import init_model,pack,HEADS,CFG
from train_mix import schedule
from segmentation import prepare
from shortcuts import OUT,REPORT
from common import digest,read,write,ROOT,RUN
from pilot import lr_at,save

def rms(x,g):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*g

def affine(a,b,lag):
    step=lag
    # Inclusive Hillis-Steele. No inverse and no division by a cumulative product.
    while step<a.shape[1]:
        tail=a[:,step:]
        b=torch.cat((b[:,:step],b[:,step:]+tail*b[:,:-step]),1)
        a=torch.cat((a[:,:step],tail*a[:,:-step]),1)
        step*=2
    return b

def mix(raw,mode,cfg):
    if mode=='attention':
        B,T,_=raw.shape
        q,k,v=raw.reshape(B,T,3,cfg['heads'],-1).permute(2,0,3,1,4)
        d=q.shape[-1]
        omega=10000.**(-torch.arange(0,d,2,device=q.device,dtype=q.dtype)/d)
        angle=torch.arange(T,device=q.device)[:,None]*omega[None,:]
        co,si=angle.cos(),angle.sin()
        def rotate(z):
            a,b=z[...,0::2],z[...,1::2]
            return torch.stack((a*co-b*si,a*si+b*co),-1).reshape(z.shape)
        h=F.scaled_dot_product_attention(rotate(q),rotate(k),v,is_causal=True)
        return h.transpose(1,2).reshape(B,T,-1)
    a,b,v=raw.chunk(3,-1)
    a=a.sigmoid()
    update=(1-a)*v.tanh()
    lags=cfg['models'][mode]
    parts=[]
    for lag,alpha,u in zip(lags,a.chunk(len(lags),-1),update.chunk(len(lags),-1)):
        h=affine(alpha,u,lag)
        parts.append(h if mode=='post' else F.pad(h,(0,0,lag,0))[:,:h.shape[1]])
    return b.sigmoid()*torch.cat(parts,-1)

def hidden(w,x,mode,cfg=CFG):
    h=w['E'][x]
    for i in range(cfg['layers']):
        j=str(i)
        y=mix(rms(h,w[j+'a'])@w[j+'W'],mode,cfg)
        h=h+y@w[j+'O']
        z,v=(rms(h,w[j+'b'])@w[j+'G']).chunk(2,-1)
        h=h+(F.silu(z)*v)@w[j+'R']
    return rms(h,w['final'])

def objective(w,mode,head,batch,cfg=CFG):
    device=w['E'].device
    def tensor(x): return torch.as_tensor(x,device=device,dtype=torch.long)
    ids,ys,pos,loc=map(tensor,batch[:4])
    h=hidden(w,ids,mode,cfg)
    B,T,D=h.shape
    lengths,ns,_=loc.T
    if head=='extract':
        q=h[torch.arange(B,device=device),pos[:,0]]
        u=(q@w['H']).reshape(B,2,D)
        ix=torch.arange(T,device=device)
        keys=h[:,(ix+(ix>=3)).clamp_max(T-1)]
        score=(u@keys.transpose(1,2))*D**-.5
        lp=score.masked_fill(ix[None,None,:]>=(lengths+3)[:,None,None],-torch.inf).log_softmax(-1)
        losses=[]
        for i,pairs in enumerate(batch[-1]):
            a,b=tensor(pairs).T
            losses.append(-torch.logsumexp(lp[i,0,a]+lp[i,1,b],0))
        return torch.stack(losses).sum(),B*2
    J=ys.shape[1]
    bi,ti=torch.where(torch.arange(J,device=device)[None,:]<ns[:,None])
    q=h[bi,pos[bi,ti]]
    p,u=(q@w['H']).chunk(2,-1)
    z=q+p.tanh()*u.sigmoid()
    y=ys[bi,ti]
    logpy=-F.cross_entropy(z@w['E'].T,y,reduction='none')
    if head=='generate': return -logpy.sum(),y.numel()
    L=4 if head=='span' else 1
    N=int(batch[3][:,0].max())
    starts=torch.arange(N,device=device)
    ell=torch.arange(L,device=device)
    keys=h[:,3:3+N]
    source=ids[:,3:3+N]
    score=(u[:,None,:]@keys[bi].transpose(1,2)).squeeze(1)*D**-.5
    score=score[:,:,None]+u[:,None,1:L+1]
    legal=starts[None,:,None]+ell<lengths[bi,None,None]
    pc=score.masked_fill(~legal,-torch.inf).flatten(1).softmax(1).reshape_as(score)
    hits=[]
    ok=legal[:,:,0]
    for k in range(L):
        symbol=ys[bi,(ti+k).clamp_max(J-1)]
        ok=ok&(source[bi[:,None],(starts+k).clamp_max(N-1)]==symbol[:,None])&((ti+k)<ns[bi])[:,None]
        hits.append(ok)
    gate=u[:,0].sigmoid().double()
    cp=(pc*torch.stack(hits,-1)).double().sum(1)*(1-gate[:,None])
    edges=cp+F.pad((gate*logpy.double().exp())[:,None],(0,L-1))
    M=edges.new_zeros((B,J,L)).index_put((bi,ti),edges)
    alpha=[M.new_ones(B)]
    for t in range(1,J+1):
        alpha.append(sum(alpha[t-l]*M[:,t-l,l-1] for l in range(1,min(t,L)+1)))
    prob=torch.stack(alpha,1)[torch.arange(B,device=device),ns]
    return -prob.log().sum(),y.numel()

def params(mode,seed,device,cfg=CFG,dtype=np.float32):
    return {k:torch.nn.Parameter(torch.from_numpy(v).to(device)) for k,v in init_model(mode,seed,cfg,dtype).items()}

def train(args):
    dev=torch.device(args.device)
    if dev.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.set_float32_matmul_precision('highest')
    data=OUT/'train.jsonl'
    assert digest(data)==json.loads((REPORT/'composition.json').read_text())['train']['sha256']
    rows=schedule(list(read(data)))
    codec=prepare('char')
    w=params(args.mode,args.seed,dev)
    decay=[z for k,z in w.items() if z.ndim>1 and k!='E']
    keep=[z for k,z in w.items() if z.ndim==1 or k=='E']
    opt=torch.optim.AdamW([dict(params=decay,weight_decay=.1),dict(params=keep,weight_decay=0.)],
                          lr=.0008,betas=(.9,.95),eps=1e-8,foreach=False)
    args.dest.mkdir(parents=True,exist_ok=True)
    stem=args.dest/f'torch-{args.mode}-{args.head}-{args.seed}'
    path=stem.with_suffix('.pt')
    config=dict(mode=args.mode,head=args.head,seed=args.seed,micro=args.micro,
        data=digest(data),vocab=digest(RUN/'vocab.json'),cfg=CFG,program=digest(Path(__file__)),
        packing=digest(ROOT/'phase2/mixture.py'),schedule=digest(ROOT/'phase2/train_mix.py'))
    hist=[]
    if path.exists():
        z=torch.load(path,map_location='cpu',weights_only=True)
        if z['config']!=config: raise ValueError('resume mismatch')
        with torch.no_grad():
            for k in w: w[k].copy_(z['model'][k])
        opt.load_state_dict(z['opt'])
        hist=z['history']
        torch.set_rng_state(z['rng'])
        del z
    for step,block in enumerate(rows,1):
        if step<=len(hist): continue
        if step>args.stop: break
        opt.zero_grad(set_to_none=True)
        total=0.
        n=0
        for j in range(0,len(block),args.micro):
            batch=pack(codec,block[j:j+args.micro],args.head)
            loss,count=objective(w,args.mode,args.head,batch)
            loss.backward()
            n+=count
            total+=float(loss.detach().cpu())
        for z in w.values(): z.grad.div_(n)
        norm=torch.nn.utils.clip_grad_norm_(list(w.values()),1.,error_if_nonfinite=True)
        for group in opt.param_groups: group['lr']=lr_at(step,len(rows),.0008)
        opt.step()
        hist.append(dict(step=step,loss=total/n,labels=n,gn=float(norm)))
        if step%16==0 or step in (1,args.stop,len(rows)):
            state=dict(config=config,model={k:z.detach() for k,z in w.items()},opt=opt.state_dict(),
                       history=hist,rng=torch.get_rng_state())
            tmp=path.with_suffix('.tmp')
            torch.save(state,tmp)
            os.replace(tmp,path)
            write(stem.with_suffix('.json'),hist)
            print(hist[-1],flush=True)
    if len(hist)==len(rows):
        save(stem.with_suffix('.npz'),{k:z.detach().cpu().numpy() for k,z in w.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=CFG['models'])
    p.add_argument('head',choices=HEADS)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dest',type=Path,default=OUT/'torch')
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--micro',type=int,default=4)
    p.add_argument('--stop',type=int,default=512)
    train(p.parse_args())
