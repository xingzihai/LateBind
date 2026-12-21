"""Parallel structural predictions from the prefix, feeding the same decoder memory."""
import torch
from torch.nn import functional as F
from pair import V2
from model import Model, D, heads, flat
from labels34 import VOCABS,N

WIDTH=112


class PlanModel(Model):
    def __init__(self,supervise=True,variant="late"):
        super().__init__('late')
        self.supervise=supervise
        self.variant=variant
        signs=torch.tensor([[(-1.)**(((i+1)&j).bit_count()) for j in range(D)] for i in range(8)])
        self.register_buffer('role_sign',signs.unsqueeze(0),persistent=False)
        self.skip_plan=False
        self.trace=False
        self.intervention=None
        invalid=torch.arange(WIDTH)[None,:]>=torch.tensor(list(map(len,VOCABS)))[:,None]
        self.register_buffer('invalid',invalid,persistent=False)

    def slots(self,h,sep,go):
        original=super().slots(h,sep,go)
        if self.skip_plan:
            return original
        pos=torch.arange(h.size(1),device=h.device)[None,:]
        valid=((pos>0)&(pos<=go[:,None]))[:,None,None,:]
        # The final eight vocabulary rows are role queries. 112 other existing
        # embeddings are shared as class prototypes. No classifier parameters.
        q=F.layer_norm(self.emb.weight[-N:],(D,))[None,:,:].expand(h.size(0),-1,-1)
        prefix=heads(self.memory(F.layer_norm(h,(D,))))
        z=F.scaled_dot_product_attention(heads(self.query(q)),prefix,prefix,attn_mask=valid)
        hidden=F.layer_norm(self.bind(flat(z))+.2*q,(D,))
        book=self.emb.weight[-N-WIDTH:-N]
        logits=F.linear(hidden,book).float().masked_fill(self.invalid,-1.e4)
        if self.training or self.trace:
            self.plan_logits=logits
        if self.variant=='S':
            return original
        probabilities=logits.softmax(-1)
        if self.intervention=='rotate':
            probabilities=probabilities.roll(1,1)
        # Only the predicted distributions feed the code path, including in training.
        plan=probabilities @ F.layer_norm(book,(D,))
        if self.variant in ('R','R0'):
            plan=plan*self.role_sign.to(plan.dtype)
        slots=heads(self.memory(F.layer_norm(plan,(D,))))
        return torch.cat((original,slots),dim=2)


def model(kind):
    if kind in ('late','R','S','R0'):
        return PlanModel(kind!='R0',kind)
    return Model('late' if kind=='base' else kind)

