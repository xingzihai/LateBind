"""Shared model, data and inference paths, no auxiliary rows in either x or y."""
from pathlib import Path as P
import sys,time,random,hashlib,json
V=P(__file__).resolve().parent
sys.path.insert(0,str(V.parent/'V3.7'))
from common import read,rows,write,dump,sha,corpus,SRC
from binding32 import codec
from train36 import CYCLE
from pair import atomic,schedule
from model import Model
from ragged34 import prefill_many,step_many
from core38 import *

def make(k,seed,device):
    torch.manual_seed(seed)
    if k.startswith('C'):m=Core()
    elif k=='G':
        from delta38 import GatedDelta
        m=GatedDelta()
    else:
        assert k in ('T','L')
        m=Model('late' if k=='L' else 'transformer')
    m.arm=k
    return m.to(device)

def optimizer(m):
    return torch.optim.AdamW(m.parameters(),lr=.0005,betas=(.9,.95),weight_decay=.05,fused=True)

def suite(label):
    if label=='novel34':f=V.parent/'V3.5/received/M/novel34.jsonl'
    elif label=='old':
        f=P('sets37/confirm.jsonl')
        assert sha(f)==read(V.parent/'V3.7/splits.json')['confirm']['sha256']
    else:
        f=P('sets')/(label+'.jsonl')
        assert sha(f)==read(V/'splits38.json')[label]['sha256']
    return list(rows(f))

def pack(pairs,span=None):
    span=span or max(len(t)-1 for t,p in pairs)
    ids=torch.tensor([t+[0]*(span+1-len(t)) for t,p in pairs])
    y=ids[:,1:].clone()
    mask=torch.arange(span)[None,:]<torch.tensor([p-1 for t,p in pairs])[:,None]
    y[mask|(y==0)]=-100
    x=ids[:,:-1].contiguous()
    assert ((x==3)==((y!=-100)&F.pad(y[:,:-1]==-100,(1,0),value=True))).all()
    assert (y==4).sum()==len(x)
    return x,y

def forward(m,x,g):
    if m.arm in ('L','T'):return m(x)
    return m(x,g)[0]

def update(m,opt,x,y,lr,g):
    opt.param_groups[0]['lr']=lr
    opt.zero_grad(set_to_none=True)
    z=forward(m,x,g)
    ce=F.cross_entropy(z.flatten(0,1),y.flatten())
    ce.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return ce.item(),norm.item()

def prefill(m,prompts,g,intervention='normal',trace=None):
    if m.arm in ('T','L'):return prefill_many(m,prompts)
    device=m.emb.weight.device
    n=max(map(len,prompts))
    x=torch.tensor([p+[0]*(n-len(p)) for p in prompts],device=device)
    end=torch.tensor(list(map(len,prompts)),device=device)-1
    return m(x,g,last=end,off=intervention=='off',trace=trace)

def step(m,t,state,g,intervention='normal'):
    if m.arm in ('T','L'):return step_many(m,t,state),state
    z,state=m(t[:,None],g,state,off=intervention=='off')
    return z[:,0],state

def change(state,intervention):
    if intervention=='clone':return tuple(x.clone() for x in state)
    if intervention=='swap':return state[:-1]+(state[-1].roll(len(state[-1])//2,0),)
    if intervention=='reverse':
        idx=torch.arange(len(state[-1]),device=state[-1].device)^1
        return state[:-1]+(state[-1][idx],)
    return state

@torch.inference_mode()
def generate(m,c,tasks,g,mode='normal',batch=64):
    result=[]
    for i in range(0,len(tasks),batch):
        group=tasks[i:i+batch]
        z,st=prefill(m,[c.prompt(r) for r in group],g,mode)
        st=change(st,mode)
        tokens=[]
        done=torch.zeros(len(group),dtype=torch.bool,device=z.device)
        for j in range(128):
            token=z.argmax(-1)
            tokens.append(token)
            done|=token==4
            if done.all() or j==127:break
            z,st=step(m,token,st,g,mode)
        for r,t in zip(group,torch.stack(tokens,1).tolist()):
            eos=4 in t
            if eos:t=t[:t.index(4)+1]
            code=r['sig']+'\n'+c.decode(t[:-1] if eos else t,r['sig'])
            result.append(dict(id=r['id'],tokens=t,code=code,eos=eos))
    return result
