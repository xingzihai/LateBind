"""Pure Gated DeltaNet, PyTorch reference, arXiv:2412.06464v1 §3.3.
Two 128-channel heads. Supports right-padded prefill and dense decoding.
"""
from core38 import *
import math

class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1,self.n2,self.outnorm=norm(256),norm(256),norm(128)
        self.qkv=linear(256,768)
        self.conv=nn.Conv1d(768,768,4,groups=768,bias=False)
        self.ab=linear(256,4)
        self.log_A=nn.Parameter(torch.empty(2).uniform_(.01,16).log())
        dt=torch.empty(2).uniform_(math.log(.001),math.log(.1)).exp()
        self.dt_bias=nn.Parameter(dt.expm1().log())
        self.g,self.o=linear(256,256),linear(256,256)
        self.up,self.val,self.down=linear(256,980),linear(256,980),linear(980,256)
    def forward(self,x,pad,M,hist,chunk):
        B,T,_=x.shape
        u=self.n1(x)
        conv=torch.cat((hist,self.qkv(u).transpose(1,2)),2)
        length=(~pad).sum(1)
        idx=length[:,None]+torch.arange(3,device=x.device)
        hist=conv.gather(2,idx[:,None].expand(-1,768,-1))
        q,k,v=F.silu(self.conv(conv)).transpose(1,2).chunk(3,-1)
        def heads(z):return z.reshape(B,T,2,128).transpose(1,2).reshape(2*B,T,128)
        q,k=[F.normalize(heads(z),dim=-1,eps=1e-8) for z in (q,k)]
        a,b=self.ab(u).chunk(2,-1)
        a=(-self.log_A.exp()*F.softplus(a+self.dt_bias)).exp().masked_fill(pad[...,None],1.)
        b=b.sigmoid().masked_fill(pad[...,None],0.)
        a,b=(z.transpose(1,2).reshape(2*B,T) for z in (a,b))
        y,M=memory(k,q,heads(v),a,b,M.flatten(0,1),chunk,post=True)
        y=self.outnorm(y.reshape(B,2,T,128)).transpose(1,2).reshape(B,T,256)
        x=x+self.o(y*F.silu(self.g(u)))
        n=self.n2(x)
        return x+self.down(F.silu(self.up(n))*self.val(n)),M.reshape(B,2,128,128),hist

class GatedDelta(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(2444,256)
        self.blocks=nn.ModuleList(Mixer() for _ in range(6))
        self.final=norm(256)
        nn.init.normal_(self.emb.weight,std=.02)
        for layer in self.modules():
            if isinstance(layer,nn.Linear):nn.init.xavier_uniform_(layer.weight)
        assert abs(sum(p.numel() for p in self.parameters())/7137920-1)<.01

    def forward(self,ids,g=0.,state=None,chunk=32,last=None,off=False,trace=None):
        assert not off
        x=self.emb(ids)
        pad=ids==0
        new=[]
        for i,layer in enumerate(self.blocks):
            M,hist=(x.new_zeros(len(x),2,128,128),x.new_zeros(len(x),768,3)) if state is None else state[2*i:2*i+2]
            x,M,hist=layer(x,pad,M,hist,chunk)
            new.extend((M,hist))
        if last is not None:x=x[torch.arange(len(ids),device=ids.device),last]
        return F.linear(self.final(x),self.emb.weight),tuple(new)
