"""One simultaneous batch with different prefix lengths and per-row RoPE positions."""
import torch
from torch.nn import functional as F
from pair import V2
from model import Attention,heads,flat,WINDOW,CONTEXT


@torch.inference_mode()
def prefill_many(m,prompts):
    # Right padding is causal. Only gather live positions into the incremental state.
    device=m.emb.weight.device
    lengths=list(map(len,prompts))
    width=max(lengths)
    if min(lengths)<3 or width>CONTEXT:
        raise ValueError('invalid prefix length')
    x=torch.tensor([r+[0]*(width-len(r)) for r in prompts],device=device)
    end=torch.tensor(lengths,device=device)
    batch=torch.arange(len(prompts),device=device)
    state={'end':end}
    h=m.emb(x)
    for j,b in enumerate(m.blocks):
        z=b.n1(h)
        op=b.mix
        if isinstance(op,Attention):
            q,k,v=map(heads,op.qkv(z).chunk(3,-1))
            q,k=op.rotate(q,0),op.rotate(k,0)
            if op.local and width>WINDOW:
                context=F.scaled_dot_product_attention(q,k,v,attn_mask=op.causal_window(width))
            else:
                context=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            h=h+op.proj(flat(context))
            cap=min(width,WINDOW) if op.local else width
            ix=end[:,None]+torch.arange(-cap,0,device=device)
            gather=ix.clamp_min(0)[:,None,:,None].expand(-1,k.size(1),-1,k.size(3))
            state[j]={'kv':(k.gather(2,gather),v.gather(2,gather)),'mask':ix>=0}
        else:
            g,v=op.gv(z).chunk(2,-1)
            v=op.weights(width)@heads(v)
            state[j]={'h':v.transpose(1,2)[batch,end-1][:,:,None,:].contiguous()}
            mode=getattr(op,'timing','post')
            if mode!='post':v=F.pad(v[:,:,:-1],(0,0,1,0))
            if mode=='scaled':v=op.decay*v
            h=h+op.proj(g.sigmoid()*flat(v))
        h=h+b.out(F.gelu(b.fc(b.n2(h)),approximate='tanh'))
        if m.late and j==1:
            state['m']=m.slots(h,(x==2).long().argmax(1),end-1)
    return project(m,h[batch,end-1][:,None],state),state


def project(m,h,state):
    if 'm' in state:
        h=h+m.read(m.final(h),state['m'])
    return F.linear(m.final(h[:,0]),m.emb.weight)


@torch.inference_mode()
def step_many(m,token,state):
    pos=state['end']
    state['end']=pos+1
    h=m.emb(token[:,None])
    for j,b in enumerate(m.blocks):
        op=b.mix
        cache=state[j]
        if not isinstance(op,Attention):
            h=b(h,cache)
            continue
        q,k,v=map(heads,op.qkv(b.n1(h)).chunk(3,-1))
        c=op.cos.index_select(0,pos)[:,None,None,:].to(q.dtype)
        s=op.sin.index_select(0,pos)[:,None,None,:].to(q.dtype)
        def rotate(x):
            a,z=x[...,::2],x[...,1::2]
            return torch.stack((a*c-z*s,a*s+z*c),-1).flatten(-2)
        pk,pv=cache['kv']
        k=torch.cat((pk,rotate(k)),2)
        v=torch.cat((pv,v),2)
        mask=F.pad(cache['mask'],(0,1),value=True)
        if op.local:
            k,v,mask=k[:,:,-WINDOW:],v[:,:,-WINDOW:],mask[:,-WINDOW:]
        cache.update(kv=(k,v),mask=mask)
        out=F.scaled_dot_product_attention(rotate(q),k,v,attn_mask=mask[:,None,None,:])
        h=h+op.proj(flat(out))
        h=h+b.out(F.gelu(b.fc(b.n2(h)),approximate='tanh'))
    return project(m,h,state)

