"""LateBind-7M, short-sequence PyTorch training variant. Input = BOS plus up to 23 characters."""
import math
import torch
from torch import nn
import torch.nn.functional as F

D=256
VOC=8192
def linear(a,b):
    return nn.Linear(a,b,bias=False)

def scan(f, update):
    # Inclusive parallel prefix of composed affine maps, without reciprocal products.
    shift=1
    while shift < f.shape[1]:
        update=torch.cat((update[:,:shift],update[:,shift:]+f[:,shift:]*update[:,:-shift]),1)
        if shift*2<f.shape[1]:
            f=torch.cat((f[:,:shift],f[:,shift:]*f[:,:-shift]),1)
        shift*=2
    return update

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.RMSNorm(D,eps=1e-6)
        self.norm2=nn.RMSNorm(D,eps=1e-6)
        self.fv=linear(D,2*D)
        self.b=nn.Parameter(torch.ones(D))
        self.wo=linear(D,D)
        self.w12=linear(D,4*D)
        self.w3=linear(2*D,D)
    def forward(self,x):
        f,v=self.fv(self.norm1(x)).chunk(2,-1)
        f=(f+self.b).sigmoid().clamp_min(0.15)
        x=x+self.wo(scan(f,(1-f)*v.tanh()))
        a,b=self.w12(self.norm2(x)).chunk(2,-1)
        return x+self.w3(F.silu(a)*b)

class LateBind(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(VOC,D)
        nn.init.normal_(self.emb.weight,std=.035)
        self.blocks=nn.ModuleList([Block() for _ in range(8)])
        self.norm=nn.RMSNorm(D,eps=1e-6)
        self.qkv=linear(D,D+128)
        self.proj=linear(D,D)
        self.final=nn.RMSNorm(D,eps=1e-6)
        self.read=linear(D,320)
        self.bias=nn.Parameter(torch.ones(4,32))
        self.out=linear(128,D)
        self.key=linear(D,64)
        self.query=linear(D,64)
        self.val=linear(D,16)
        t=torch.arange(64)
        age=t[:,None]-t[None,:]
        a=-torch.tensor([.5,.125,.03125,.0078125])[:,None,None]*age
        self.register_buffer("mask",a.masked_fill(age<0,-torch.inf),persistent=False)
    def attend(self,x):
        B,T,_=x.shape
        q,k,v=self.qkv(self.norm(x)).split([D,64,64],-1)
        q=q.reshape(B,T,4,64).transpose(1,2)
        a=((q@k[:,None].transpose(-2,-1))/8+self.mask[None,:,:T,:T]).softmax(-1)
        return self.proj((a@v[:,None]).transpose(1,2).reshape(B,T,D))
    def encode(self,ids):
        assert ids.shape[1]<=24
        x=self.emb(ids)*8
        for i,block in enumerate(self.blocks):
            x=block(x)
            if i==3:x=x+self.attend(x)
        return self.final(x)
    def retrieve(self,h):
        # Only the first five known characters are accessible. No answer tokens in memory.
        prefix=h[:,1:6].detach()
        mean=prefix.mean(1)
        k=F.normalize(self.key(mean),dim=-1)
        q=F.normalize(self.query(prefix[:,-1]),dim=-1)
        scores=16*q@k.T
        ids=scores.topk(min(4,len(k)),dim=-1).indices
        m=self.val(mean)[ids]
        if len(k)<4:m=F.pad(m,(0,0,0,4-len(k)))
        return m,scores
    def factors(self,h):
        f,u,v=self.read(h).reshape(len(h),-1,4,80).split([32,32,16],-1)
        f=(f+self.bias).sigmoid().clamp_min(.15)
        return f,(1-f)*u.tanh(),F.normalize(v,dim=-1)
    def combine(self,h,m):
        f,u,v=self.factors(h[:,5:])
        z=scan(f,u*(v*m[:,None]).sum(-1,keepdim=True))
        return torch.cat([h[:,:5],h[:,5:]+self.out(z.flatten(2))],1)
    def forward(self,ids,mode='bound',last=False):
        h=self.encode(ids)
        scores=None
        if h.size(1)>5 and mode!='off':
            m,scores=self.retrieve(h)
            if mode=='shuffle':m=m.roll(1,0)
            h=self.combine(h,m)
        return F.linear(h[:,-1] if last else h,self.emb.weight),scores
