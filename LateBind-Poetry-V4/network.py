from forms import *
from base import LateBind,torch,F
import numpy as np
import collections,random
VOC=json.loads(Path('chars.json').read_text())
I={c:i for i,c in enumerate(VOC)}
names=list(FORMS)
topics=list(THEMES); moods=list(MOODS)
def ids(s):return [I.get(c,1) for c in s]
def seq(name):
    return [[7900+names.index(name),7920+min(7,left) if left else (7928 if punct=='，' else 7929),7930+stage,stage] for i,j,left,punct,rg,stage in layout(name)]
def tensorize(name,labels):
    x=torch.tensor(seq(name),dtype=torch.long)
    a=x[:,0:3].unsqueeze(0).expand(len(labels),-1,-1)
    b=labels[:,:3].unsqueeze(1).expand(-1,len(x),-1)
    return torch.cat((a,b,labels[:,3+x[:,3]].unsqueeze(-1)),2)
def controls(name,topics_=None,mood=None,rhyme=0,anchors=''):
    return [7940+topics.index(topics_) if topics_ else 0,7960+moods.index(mood) if mood else 0,
            7980+rhyme-1 if rhyme else 0]+[I.get(c,0) for c in (anchors+'    ')[:4]]
class Poetry(LateBind):
    def __init__(self):
        super().__init__()
        pos=torch.arange(128)
        age=pos[:,None]-pos[None,:]
        att=-torch.tensor([.5,.125,.03125,.0078125])[:,None,None]*age
        self.mask=att.masked_fill((age<0)|(age>=64),-torch.inf)
        self.register_buffer('gain',torch.tensor([2.3,4.,1.6,2.3,1.6,2.1,3.2]),persistent=False)
    def body(self,x,c):
        assert x.size(1)<=128
        z=self.emb(x)*8
        z=z+(self.emb(c)*(self.gain*(c!=0)).unsqueeze(-1)).sum(2)
        for i,block in enumerate(self.blocks):
            z=block(z)
            if i==3:z=z+self.attend(z)
        return self.final(z)
    def forward(self,x,c,last=False):
        h=self.body(x,c[:,:x.size(1)])
        scores=None
        if h.size(1)>5:
            pre=h[:,1:6].detach()
            mean=pre.mean(1)
            m=F.pad(self.val(mean).unsqueeze(1),(0,0,0,3))
            h=self.combine(h,m)
            if self.training:
                scores=16*(F.normalize(self.query(pre[:,-1]),dim=-1)@F.normalize(self.key(mean),dim=-1).T)
        return F.linear(h[:,-1] if last else h,self.emb.weight),scores
def load(path='best.pt'):
    m=Poetry()
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return m.eval()
def prefix(y):return F.pad(y[:,:-1],(1,0))
def neutral(name,n):
    return tensorize(name,torch.zeros(n,7,dtype=torch.long))
def corpus():return json.loads(Path('corpus.json').read_text())
