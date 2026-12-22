"""LateBind-Coder V2 and an equal-size pre-norm decoder."""
import math, torch
import torch.nn.functional as F
from torch import nn
D=320
H=5
HEAD=64
FF=1344
L=5
CONTEXT=2048
V=2444
WINDOW=64
N_PARAMS=7137920
def lin(a,b):return nn.Linear(a,b,bias=False)
def heads(x):return x.reshape(*x.shape[:2],H,HEAD).transpose(1,2)
def flat(x):return x.transpose(1,2).reshape(x.shape[0],-1,D)
class Attention(nn.Module):
    def __init__(self,local):
        super().__init__()
        self.local=local
        self.qkv=lin(D,3*D);self.proj=lin(D,D)
        t=torch.arange(CONTEXT)
        angles=torch.outer(t.float(),10000.**(-torch.arange(0,HEAD,2)/HEAD))
        self.register_buffer('cos',angles.cos(),persistent=False)
        self.register_buffer('sin',angles.sin(),persistent=False)
        t=t[:384]
        age=t[:,None]-t[None,:]
        self.register_buffer('mask',torch.zeros_like(age,dtype=torch.float32).masked_fill((age<0)|(age>=WINDOW),-torch.inf),persistent=False)
    def rotate(self,q,offset):
        end=offset+q.size(2)
        if end>CONTEXT:raise ValueError('position limit')
        a,b=q[...,::2],q[...,1::2]
        c,s=self.cos[offset:end].to(q.dtype),self.sin[offset:end].to(q.dtype)
        return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2)
    def causal_window(self,t):
        if t<=len(self.mask):return self.mask[:t,:t]
        z=torch.arange(t,device=self.mask.device)
        age=z[:,None]-z[None,:]
        return self.mask.new_zeros((t,t)).masked_fill((age<0)|(age>=WINDOW),-torch.inf)
    def forward(self,x,cache=None):
        q,k,v=map(heads,self.qkv(x).chunk(3,-1))
        offset=cache.get('position',0) if cache is not None else 0
        q,k=self.rotate(q,offset),self.rotate(k,offset)
        if cache is not None:cache['position']=offset+x.shape[1]
        if cache is not None:
            if 'kv' in cache:
                pk,pv=cache['kv']
                k=torch.cat((pk,k),2);v=torch.cat((pv,v),2)
            if self.local:k,v=k[:,:,-WINDOW:],v[:,:,-WINDOW:]
            cache['kv']=(k,v)
            z=F.scaled_dot_product_attention(q,k,v)
        elif self.local and x.shape[1]>WINDOW:
            t=x.shape[1];z=F.scaled_dot_product_attention(q,k,v,attn_mask=self.causal_window(t))
        else:z=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return self.proj(flat(z))
class Recurrence(nn.Module):
    """5 leaky state banks. Train with the triangular form, decode with constant state."""
    def __init__(self):
        super().__init__()
        self.gv=lin(D,2*D);self.proj=lin(D,D)
        decay=torch.tensor([.15,.48,.72,.86,.94])
        self.register_buffer('decay',decay[:,None,None],persistent=False)
        t=torch.arange(384)
        a=(t[:,None]-t[None,:]).clamp_min(0)
        self.register_buffer('kernel',((1-self.decay)*self.decay**a).tril(),persistent=False)
    def weights(self,t):
        if t<=self.kernel.size(-1):return self.kernel[:,:t,:t]
        z=torch.arange(t,device=self.decay.device)
        a=(z[:,None]-z[None,:]).clamp_min(0)
        return ((1-self.decay)*self.decay**a).tril()
    def forward(self,x,cache=None):
        g,v=self.gv(x).chunk(2,-1);v=heads(v)
        mode=getattr(self,'timing','post')
        if cache is None:
            t=x.shape[1]
            h=self.weights(t)@v
            if mode!='post':
                h=F.pad(h[:,:,:-1],(0,0,1,0))
        else:
            prev=cache.get('h',None)
            h=self.decay*(0 if prev is None else prev)+(1-self.decay)*v
            cache['h']=h
            if mode!='post':h=torch.zeros_like(v) if prev is None else prev
        if mode=='scaled':h=self.decay*h
        return self.proj(g.sigmoid()*flat(h))
class Block(nn.Module):
    def __init__(self,late,i):
        super().__init__()
        self.n1=nn.LayerNorm(D);self.n2=nn.LayerNorm(D)
        self.mix=Recurrence() if late and i in (1,2,4) else Attention(late)
        self.fc=lin(D,FF);self.out=lin(FF,D)
    def forward(self,x,cache=None):
        x=x+self.mix(self.n1(x),cache)
        return x+self.out(F.gelu(self.fc(self.n2(x)),approximate='tanh'))
class Model(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ('late','transformer')
        self.late=kind=='late'
        self.emb=nn.Embedding(V,D)
        self.blocks=nn.ModuleList([Block(self.late,i) for i in range(L)])
        self.final=nn.LayerNorm(D)
        if self.late:
            self.memory=lin(D,D);self.query=lin(D,D);self.bind=lin(D,D)
        for p in self.modules():
            if isinstance(p,(nn.Linear,nn.Embedding)):nn.init.normal_(p.weight,std=.022)
        for b in self.blocks:
            for w in [b.mix.proj,b.out]:nn.init.normal_(w.weight,std=.012)
        assert sum(p.numel() for p in self.parameters())==N_PARAMS
    def slots(self,h,sep,go):
        # Pooled instruction + 5 positions around arguments, without function body.
        t=torch.arange(h.shape[1],device=h.device)[None,:]
        masks=torch.stack(((t>0)&(t<=sep[:,None]//2),(t>sep[:,None]//2)&(t<sep[:,None]),t==sep[:,None],t==go[:,None]),1)
        pooled=F.normalize(masks.to(h.dtype),p=1,dim=-1)@h
        pos=(go[:,None]-torch.arange(1,6,device=h.device)).clamp_min(0)
        args=h.gather(1,pos[...,None].expand(-1,-1,h.size(2)))
        memory=torch.cat((pooled,args),1)
        return heads(self.memory(F.layer_norm(memory,(D,))))
    def read(self,h,m):
        q=heads(self.query(h))
        return self.bind(flat(F.scaled_dot_product_attention(q,m,m)))
    def forward(self,x,disable=False):
        if x.shape[1]>CONTEXT:raise ValueError("context limit")
        t=torch.arange(x.shape[1],device=x.device)
        h=self.emb(x)
        late=self.late and not disable
        if late:sep=(x==2).long().argmax(1);go=(x==3).long().argmax(1)
        for i,b in enumerate(self.blocks):
            h=b(h)
            if i==1 and late:m=self.slots(h,sep,go)
        if late:
            visible=(t[None,:]>=go[:,None])&(go[:,None]>0)
            h=h+self.read(self.final(h),m)*visible[:,:,None]
        return F.linear(self.final(h),self.emb.weight)
    def stream(self,tok,state,disable=False):
        # Prompt lengths are equal within a decode batch.
        i=state.get('i',0);state['i']=i+1
        h=self.emb(tok[:,None])
        late=self.late and not disable
        for j,b in enumerate(self.blocks):
            h=b(h,state.setdefault(j,{}))
            if j==1 and late and 'm' not in state:
                state.setdefault('prefix',[]).append(h)
                state.setdefault('ids',[]).append(tok)
                if i==state['prompt']-1:
                    ids=torch.stack(state.pop('ids'),1)
                    mem=torch.cat(state.pop('prefix'),1)
                    state['m']=self.slots(mem,(ids==2).long().argmax(1),(ids==3).long().argmax(1))
        if late and 'm' in state:h=h+self.read(self.final(h),state['m'])
        return F.linear(self.final(h[:,0]),self.emb.weight)
def load(kind,path=None,device='cpu'):
    m=Model(kind)
    m.load_state_dict(torch.load(path or kind+'.pt',map_location='cpu',weights_only=True))
    return m.to(device).eval()
