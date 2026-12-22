from model import *
from dataset import Codec
import argparse
from pathlib import Path

@torch.inference_mode()
def prefill(model,x,disable=False):
    """In parallel over prompt positions. x: [batch, prompt length] ending in GO."""
    t=torch.arange(x.shape[1],device=x.device);h=model.emb(x)
    state={'i':len(t),'prompt':len(t)}
    for j,b in enumerate(model.blocks):
        z=b.n1(h); op=b.mix
        if isinstance(op,Attention):
            q,k,v=map(heads,op.qkv(z).chunk(3,-1))
            q,k=op.rotate(q,0),op.rotate(k,0)
            if op.local and len(t)>WINDOW:
                out=F.scaled_dot_product_attention(q,k,v,attn_mask=op.causal_window(len(t)))
            else:out=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            if op.local:k,v=k[:,:,-WINDOW:],v[:,:,-WINDOW:]
            state[j]={'position':len(t),'kv':(k.contiguous(),v.contiguous())}
            h=h+op.proj(flat(out))
        else:
            g,v=op.gv(z).chunk(2,-1)
            v=op.weights(len(t))@heads(v)
            state[j]={'h':v[:,:,-1:].clone()}
            mode=getattr(op,'timing','post')
            if mode!='post':v=F.pad(v[:,:,:-1],(0,0,1,0))
            if mode=='scaled':v=op.decay*v
            h=h+op.proj(g.sigmoid()*flat(v))
        h=h+b.out(F.gelu(b.fc(b.n2(h)),approximate='tanh'))
        if model.late and not disable and j==1:
            state['m']=model.slots(h,(x==2).long().argmax(1),(x==3).long().argmax(1))
    h=h[:,-1:]
    if 'm' in state:h=h+model.read(model.final(h),state['m'])
    return F.linear(model.final(h[:,0]),model.emb.weight),state

@torch.inference_mode()
def greedy(model,ids,limit=128,disable=False):
    x=torch.tensor(ids,device=model.emb.weight.device)
    if x.shape[1]>CONTEXT:raise ValueError('Prompt exceeds 2048 tokens')
    logits,cache=prefill(model,x,disable)
    finished=torch.zeros(len(ids),device=x.device,dtype=torch.bool)
    out=[]
    limit=min(limit,CONTEXT+1-x.shape[1])
    for i in range(limit):
        token=logits.argmax(1)
        out.append(token);finished|=token==4
        if bool(finished.all()) or i==limit-1:break
        logits=model.stream(token,cache,disable)
    out=torch.stack(out,1).tolist()
    return [(seq[:seq.index(4)],True) if 4 in seq else (seq,False) for seq in out]

@torch.inference_mode()
def check(model,examples):
    errors=[];codec=Codec();device=model.emb.weight.device
    for ex in examples:
        a,p=codec.pair(ex)
        x=torch.tensor([a[:-1]],device=device)
        ref=model(x)
        log,state=prefill(model,x[:,:p])
        errors.append((ref[:,p-1]-log).abs().max().item())
        for i in range(p,x.shape[1]):
            actual=model.stream(x[:,i],state)
            errors.append((ref[:,i]-actual).abs().max().item())
        new=x.clone();new[:,p:]=17
        errors.append((model(new)[:,:p]-ref[:,:p]).abs().max().item())
    err=max(errors)
    if err>0.002:raise AssertionError(err)
    return err
if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Generate one raw completion per model, without executing it.')
    ap.add_argument('--task',default='Use a loop to sum squares for elements of nums that are positive.')
    ap.add_argument('--signature',default='def solve(nums):')
    ap.add_argument('--weights',default='run')
    ap.add_argument('--device',default='cpu')
    args=ap.parse_args()
    torch.set_num_threads(2)
    c=Codec()
    for kind in ['late','transformer']:
        net=load(kind,Path(args.weights)/(kind+'.pt'),args.device)
        ids=c.prompt({'task':args.task,'sig':args.signature})
        answer,done=greedy(net,[ids])[0]
        print(kind,'(EOS)' if done else '(limit)')
        print(args.signature+'\n'+c.dec(answer))
