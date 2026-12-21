"""V3. Reallocate unused memory slots and the retrieval-only training projections. All new mappings are causal."""
from network import *
from base import scan
from functools import lru_cache

@lru_cache(None)
def structure(name):
    positions=layout(name)
    T=len(positions)
    matrix=torch.zeros(3,T,T)
    anchors=torch.zeros(T,dtype=torch.long)
    first={}
    for t,(line,col,left,p,r,stage) in enumerate(positions):
        for k,sel in enumerate(([0],list(range(line)),[line-1])):
            src=[s+1 for s,(i,j,d,*_) in enumerate(positions[:t]) if i in sel and i<line and d>0]
            if src:matrix[k,t,src]=1/len(src)**.66
        if r>=0 and left==1:
            anchors[t]=first.setdefault(r,t+1) if r in first else 0
            if r not in first:first[r]=t+1
    real=torch.tensor([float(p[2]>0) for p in positions])
    return matrix,anchors,real

class Verse(Poetry):
    def __init__(self):
        super().__init__()
        del self.key,self.query
        self.mixed_rhyme=False
        self.read=torch.nn.Linear(256,80,bias=False)
        self.out=torch.nn.Linear(32,256,bias=False)
        self.bias=torch.nn.Parameter(torch.ones(32))
        self.phone=torch.nn.Parameter(torch.zeros(8192,12))
        self.tone=torch.nn.Parameter(torch.zeros(8192))
        self.metre=torch.nn.Parameter(torch.zeros(13,128,2))
        self.scene=torch.nn.Linear(256,32,bias=False)
        self.mix=torch.nn.Parameter(torch.full((3,256),.09))
        self.style=torch.nn.Parameter(torch.tensor([8.3,-5.,1.,-.35,-.4,-1.45,-.18,.08]).repeat(12,1))
    @torch.no_grad()
    def initialize(self):
        src=torch.load('v2.pt',weights_only=True,map_location='cpu')
        for k in ('query.weight','key.weight'):del src[k]
        src['read.weight']=src['read.weight'][:80]
        src['out.weight']=src['out.weight'][:,:32]
        src['bias']=src['bias'][0]
        src.update(torch.load('sound.pt',weights_only=True,map_location='cpu'))
        assert len(self.load_state_dict(src,strict=False).missing_keys)==4
        d=corpus()['train']
        for j,(name,works) in enumerate(d.items()):
            x=torch.tensor([ids(t) for t in works])
            v=self.tone[x]
            # Fit two soft positional tendencies, selected by the second known character's tone.
            def observed(z):
                return .5*((1+(z>0).sum(0))/(1+(z<0).sum(0))).log().clamp(-3.7,3.7)
            b=observed(v)
            if j<4 or j==12:
                p=observed(v[v[:,1]>0]);n=observed(v[v[:,1]<0])
                b[2:]=.5*(p+n)[2:]
                self.metre[j,2:x.shape[1],1]=.5*(p-n)[2:]
            self.metre[j,:x.shape[1],0]=b
    def recall(self,raw,form,t0=0):
        A=structure(names[form])[0][:,t0:raw.size(1),:raw.size(1)]
        x=(A[:,None]@raw.unsqueeze(0))
        return (x*self.mix[:,None,None,:]).sum(0)+self.style[form if form!=12 else 3,7]*F.linear(self.scene(x[1]),self.scene.weight.T)
    def factors(self,h):
        f,u,v=self.read(h).split([32,32,16],-1)
        f=(f+self.bias).sigmoid().clamp_min(.15)
        return f,(1-f)*u.tanh(),F.normalize(v,dim=-1)
    def combine(self,h,m):
        f,u,v=self.factors(h[:,5:])
        z=scan(f,u*(v*m).sum(-1,keepdim=True))
        return torch.cat([h[:,:5],h[:,5:]+self.out(z)],1)
    def condition(self,y,x,form,t0=0):
        # x[:,t] is the preceding token, never the target.
        T=x.size(1);idx=torch.arange(t0,T)
        _,anchor,real=structure(names[form])
        if self.mixed_rhyme and names[form]=='西江月':
            # Both oblique endings use the same latent rhyme anchor as the level ones.
            anchor=anchor.clone()
            for t,(ln,j,left,*_) in enumerate(layout(names[form])):
                if ln in (3,7) and left==1:anchor[t]=anchor.max()

        w=self.style[form if form!=12 else 3]
        coef=self.metre[form,t0:T]
        pitch=coef[:,0].unsqueeze(0)
        if T>2:pitch=pitch+coef[:,1]*self.tone[x[:,2:3]]*(idx>=2)
        pitch=pitch*w[2]*real[t0:T]
        y=y+pitch[:,:,None]*self.tone
        sel=anchor[t0:T].nonzero().flatten()
        if len(sel):
            old=x[:,anchor[sel+t0]]
            vocab=F.normalize(self.phone,dim=1,eps=.01)
            inc=(vocab[old]@vocab.T)*w[0]
            inc.scatter_add_(2,old.unsqueeze(-1),w[1].expand(*old.shape,1))
            y.index_add_(1,sel,inc)
        lag=idx[:,None]-torch.arange(T)[None]
        valid=(lag>=0)&(lag<64)
        prev=F.pad(x[:,:-1],(1,0))
        same=(prev[:,None,:]==x[:,t0:,None])&(prev[:,None,:]>3)
        penalties=(w[3]+w[4]*(lag==0)+w[5]*same+w[6]*(lag<6))*valid*(x[:,None,:]>3)
        y.scatter_add_(2,x[:,None,:].expand(-1,len(idx),-1),penalties)
        return y
    def forward(self,x,c,last=False):
        form=int(c[0,0,0])-7900
        c=c[:,:x.size(1)]
        raw=self.emb(x)*8
        z=raw+self.recall(raw,form)+(self.emb(c)*(self.gain*(c!=0)).unsqueeze(-1)).sum(2)
        for i,block in enumerate(self.blocks):
            z=block(z)
            if i==3:z=z+self.attend(z)
        h=self.final(z)
        if h.size(1)>5:h=self.combine(h,self.val(h[:,1:6].mean(1)).unsqueeze(1))
        start=x.size(1)-1 if last else 0
        y=self.condition(F.linear(h[:,start:],self.emb.weight),x,form,start)
        y[:,:,len(VOC):]=-1.e4
        return (y[:,0] if last else y),h
def load3(path='v3.pt'):
    m=Verse();m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    m.mixed_rhyme=Path(path).name!='best.pt'
    return m.eval()
