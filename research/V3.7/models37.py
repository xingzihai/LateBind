from common import SRC
from plan34 import model,AuxT,PlanModel,WIDTH,N,VOCABS
from model import Model,heads,flat,D
import torch
from torch.nn import functional as F

ARMS={'P1':['transformer','Taux','shuffle','base','S'],
      'O':['TO','LO'],'mix':['TD','TV','TN','LD','LV','LN']}

class CommonHead(Model):
    """No trainable tensors beyond the inherited tied embeddings and backbone."""
    def __init__(self,arm):
        super().__init__('late' if arm[0]=='L' else 'transformer')
        self.arm=arm
        self.trace=False
        invalid=torch.arange(WIDTH)[None,:]>=torch.tensor(list(map(len,VOCABS)))[:,None]
        self.register_buffer('invalid',invalid,persistent=False)

    def probe(self,h,go):
        pos=torch.arange(h.size(1),device=h.device)
        mask=((pos>0)&(pos<=go[:,None]))[:,None,None,:]
        z=heads(F.layer_norm(h,(D,)))
        def attend(rows):
            q=F.layer_norm(rows,(D,))[None].expand(h.size(0),-1,-1)
            v=flat(F.scaled_dot_product_attention(heads(q),z,z,attn_mask=mask))
            return F.layer_norm(v+.2*q,(D,))
        book=self.emb.weight[-N-WIDTH:-N]
        self.plan_logits=F.linear(attend(self.emb.weight[-N:]),book).float().masked_fill(self.invalid,-1.e4)
        if self.trace or self.arm[1] in 'VN':
            q=self.emb.weight[-N-WIDTH-1:-N-WIDTH]
            self.version=F.linear(attend(q)[:,0],book[:2]).float()

    def forward(self,x,disable=False):
        h=self.emb(x)
        go=(x==3).long().argmax(1)
        for i,b in enumerate(self.blocks):
            h=b(h)
            if i==1:
                if self.training or self.trace:self.probe(h,go)
                if self.late and not disable:m=self.slots(h,(x==2).long().argmax(1),go)
        if self.late and not disable:
            t=torch.arange(x.shape[1],device=x.device)
            visible=(t[None,:]>=go[:,None])&(go[:,None]>0)
            h=h+self.read(self.final(h),m)*visible[:,:,None]
        return F.linear(self.final(h),self.emb.weight)

def make(k):
    if k in ARMS['O']+ARMS['mix']:return CommonHead(k)
    net=model('Taux' if k=='shuffle' else k)
    net.arm=k
    return net

def mixed(net,x,y):
    k=net.arm
    n=10 if isinstance(net,CommonHead) else 16
    target=y[:,-n:]
    with torch.autocast('cuda',dtype=torch.float16,cache_enabled=False):
        code=F.cross_entropy(net(x[:,:-n]).flatten(0,1),y[:,:-n].flatten())
        loss=code
        aux=ver=code.new_zeros(())
        if k not in ('base','transformer'):
            l=target[:,8:] if k=='shuffle' else target[:,:8]
            aux=F.cross_entropy(net.plan_logits.flatten(0,1),l.flatten())
            loss=loss+.2*aux
        if isinstance(net,CommonHead) and k[1] in 'VN':
            l=target[:,8 if k[1]=='V' else 9]
            ver=F.cross_entropy(net.version,l,reduction='sum')/(l!=-100).sum().clamp_min(1)
            loss=loss+.2*ver
    (loss*128.).backward()
    params=tuple(net.parameters())
    torch._foreach_mul_([p.grad for p in params],1/128.)
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=False)
    return torch.stack([t.detach() for t in (loss,norm,code,aux,ver)])
