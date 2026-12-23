"""LateBind-Core 0.1 Coder. B,T,D inputs, state stores column-map M[B,V,K]."""
import torch
from torch import nn
from torch.nn import functional as F

def gain(arm,p):
    return {'CR':min(2.,max(0.,4*p-1)), 'C0':0.,'C2':2.,'CJ':2.*(p>=.5)}[arm]

def phi(x,g):
    z=F.normalize(x,dim=-1,eps=1e-8)
    if not torch.is_tensor(g) and g==0:return z
    # Keep inactive zero branch away from the normalization threshold.
    scale=torch.where(g==0,torch.ones_like(g),g) if torch.is_tensor(g) else g
    y=F.normalize(torch.sin((8*scale)*z),dim=-1,eps=1e-8)
    return torch.where(g==0,z,y) if torch.is_tensor(g) else y

def scan(a,b,prev):
    """Work-efficient inclusive scan of affine maps. Odd rows are pair endpoints."""
    n=a.size(1)
    if n==1:return a*prev[:,None]+b
    odd=a[:,1::2]
    ends=scan(odd*a[:,:n-1:2],b[:,1::2]+odd*b[:,:n-1:2],prev)
    starts=a[:,::2]*torch.cat((prev[:,None],ends[:,:(n-1)//2]),1)+b[:,::2]
    full=torch.stack((starts[:,:n//2],ends),2).flatten(1,2)
    return torch.cat((full,starts[:,-1:]),1) if n%2 else full

def recurrent(a,b,prev):
    states=[]
    for decay,add in zip(a.unbind(1),b.unbind(1)):
        prev=decay*prev+add
        states.append(prev)
    return torch.stack(states,1)

def sequential(k,q,v,a,b,M,post=False):
    out=[]
    for key,query,value,alpha,beta in zip(*(x.unbind(1) for x in (k,q,v,a,b))):
        U=alpha[:,None,None]*M
        error=value-(U@key.unsqueeze(-1)).squeeze(-1)
        M=U+(beta[:,None]*error).unsqueeze(-1)*key.unsqueeze(-2)
        out.append(((M if post else U)@query.unsqueeze(-1)).squeeze(-1))
    return torch.stack(out,1),M

def prefix(x):return x.cumprod(1)

def memory(k,q,v,a,b,M,chunk=32,post=False):
    if not chunk or k.size(1)==1:return sequential(k,q,v,a,b,M,post)
    out=[]
    for K,Q,V,A,B in zip(*(x.split(chunk,1) for x in (k,q,v,a,b))):
        n=K.size(1)
        idx=torch.arange(n,device=K.device)
        lower=idx[:,None]>idx[None,:]
        # L_ij = product(A[j+1:i+1]); no division, including at resets.
        L=prefix(torch.where(lower,A[:,:,None],1.))
        p=prefix(A).unsqueeze(-1)
        S=((K@K.mT)*L*B[:,:,None]).tril(-1)
        rhs=B[:,:,None]*(V-p*(K@M.mT))
        D=torch.linalg.solve_triangular(S,rhs,upper=False,unitriangular=True)
        out.append(p*(Q@M.mT)+((Q@K.mT)*L.tril(0 if post else -1))@D)
        M=p[:,-1:]*M+(D*L[:,-1,:,None]).mT@K
    return torch.cat(out,1),M

def norm(d):return nn.RMSNorm(d,eps=1e-6)
def linear(i,o):return nn.Linear(i,o,bias=False)

class Layer(nn.Module):
    def __init__(self,d,f):
        super().__init__()
        self.n1,self.n2=norm(d),norm(d)
        self.a,self.b=nn.Linear(d,d),nn.Linear(d,d)
        self.z,self.g,self.o=[linear(d,d) for _ in range(3)]
        self.up,self.val,self.down=linear(d,f),linear(d,f),linear(f,d)

    def forward(self,x,prev,pad,reset,chunk):
        u=self.n1(x)
        a=self.a(u).sigmoid()
        delta=(1-a)*self.b(u).sigmoid()*self.z(u).tanh()
        if reset is not None:a=a.masked_fill(reset[...,None],0)
        a=a.masked_fill(pad[...,None],1.)
        delta=delta.masked_fill(pad[...,None],0.)
        s=(scan if chunk else recurrent)(a,delta,prev)
        y=x+self.o(self.g(u).sigmoid()*s)
        n=self.n2(y)
        return y+self.down(F.silu(self.up(n))*self.val(n)),s[:,-1].contiguous()

class Core(nn.Module):
    def __init__(self):
        super().__init__()
        d=256
        self.emb=nn.Embedding(2444,d)
        self.layers=nn.ModuleList(Layer(d,964) for _ in range(6))
        self.nm,self.final=norm(d),norm(d)
        self.k,self.q,self.v=linear(d,64),linear(d,64),linear(d,128)
        self.ctrl,self.back=linear(d,3),linear(128,d)
        self.register_buffer('offset',torch.tensor([6.,-2.,0.]))
        with torch.no_grad():
            self.emb.weight.normal_(std=.02)
            for m in self.modules():
                if isinstance(m,nn.Linear):nn.init.xavier_uniform_(m.weight)
            for layer in self.layers:
                layer.a.weight.zero_()
                layer.a.bias.copy_(torch.logit(2**(-1/torch.tensor([2.,8.,32.,128.]))).repeat_interleave(64))
                layer.b.bias.zero_()
            self.q.weight.copy_(self.k.weight)
            self.ctrl.weight[0].zero_()
        assert sum(p.numel() for p in self.parameters())==7139584

    def initial(self,b):
        new=self.emb.weight.new_zeros
        return tuple(new(b,256) for _ in self.layers)+(new(b,128,64),)

    def forward(self,ids,g,state=None,chunk=32,reset=None,off=False,trace=None,last=None):
        if state is None:state=self.initial(len(ids))
        pad=ids==0
        h=self.emb(ids)
        new=[]
        for layer,s in zip(self.layers,state[:-1]):
            h,end=layer(h,s,pad,reset,chunk)
            new.append(end)
        u=self.nm(h)
        k,q=phi(self.k(u),g),phi(self.q(u),g)
        v=self.v(u).tanh()
        a,b,r=(self.ctrl(u)+self.offset).sigmoid().unbind(-1)
        if reset is not None:a=a.masked_fill(reset,0.)
        a,b=a.masked_fill(pad,1.),b.masked_fill(pad,0.)
        m,M=memory(k,q,v,a,b,state[-1],chunk)
        residual=r.unsqueeze(-1)*self.back(m)
        if trace is not None:trace.update(k=k,q=q,a=a,b=b,r=r,h=h,residual=residual,M=M)
        z=h if off else h+residual
        if last is not None:z=z[torch.arange(len(ids),device=ids.device),last]
        return F.linear(self.final(z),self.emb.weight),tuple(new)+(M,)
