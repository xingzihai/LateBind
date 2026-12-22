"""Use two prompt-only refinements of four latent states before the first output."""
import torch
from torch.nn import functional as F

from pair import V2
from model import Model, D, heads, flat


class PlanModel(Model):
    def __init__(self):
        super().__init__('late')
        # Existing token embeddings, not new parameters. Cues do not supply the answer.
        self.register_buffer('roles',torch.tensor([289,267,297,316]),persistent=False)
        self.skip_plan=False

    def slots(self,h,sep,go):
        if self.skip_plan:
            return super().slots(h,sep,go)
        t=torch.arange(h.size(1),device=h.device)[None,:]
        middle=sep[:,None]//2
        masks=torch.stack(((t>0)&(t<=middle),(t>middle)&(t<sep[:,None]),
                           t==sep[:,None], t==go[:,None]),1)
        pooled=F.normalize(masks.to(h.dtype),p=1,dim=-1)@h
        pos=(go[:,None]-torch.arange(1,6,device=h.device)).clamp_min(0)
        args=h.gather(1,pos[...,None].expand(-1,-1,D))
        # Keys and values at response positions are masked at both iterations.
        valid=((t>0)&(t<=go[:,None]))[:,None,None,:]
        memory=heads(self.memory(F.layer_norm(h,(D,))))
        cues=F.layer_norm(self.emb(self.roles),(D,))
        latent=F.layer_norm(pooled,(D,))+.35*cues
        for _ in range(2):
            q=heads(self.query(F.layer_norm(latent,(D,))))
            attn=F.scaled_dot_product_attention(q,memory,memory,attn_mask=valid)
            latent=latent+self.bind(flat(attn))
        # Preserve the last five signature slots and original incremental decoding path.
        return heads(self.memory(F.layer_norm(torch.cat((latent,args),1),(D,))))


def model(kind,use_plan):
    return PlanModel() if kind=='late' and use_plan else Model('late' if kind=='base' else kind)
