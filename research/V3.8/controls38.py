import copy
from run38 import *

def check(k,device):
    m=make(k,3800,device)
    c=codec('data')
    r=suite('train')[0]
    ids,p=c.pair(r)
    x=torch.tensor([ids[:-1]],device=device)
    states={}
    with torch.no_grad():
        z=forward(m,x,0.)
        first,st=prefill(m,[ids[:p],ids[:p-5]+[3]],0.)
        states['prompt']=float((first[0]-z[0,p-1]).abs().max())
        rest=[]
        for t in x[0,p:]:
            logits,st=step(m,t.expand(2),st,0.)
            rest.append(logits[0])
        states['decode']=float((torch.stack(rest)-z[0,p:]).abs().max())
    if k=='G':
        m=m.double() if device=='cpu' else m
        ref=copy.deepcopy(m)
        x=x[:,:35]
        y,a=m(x)
        z,b=ref(x,chunk=0)
        states['logits']=(y-z).detach().abs().max().item()
        states['end']=max(float((u-v).detach().abs().max()) for u,v in zip(a,b))
        y.square().mean().backward()
        z.square().mean().backward()
        states['grad']=max(float((u.grad-v.grad).abs().max()) for u,v in zip(m.parameters(),ref.parameters()))
        assert all(float(p.grad.norm())>0 for p in m.parameters())
    print(k,states,flush=True)
    assert max(states.values())<2e-5
    states['params']=sum(p.numel() for p in m.parameters())
    return states
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    dump('controls-'+sys.argv[1]+'.json',{k:check(k,sys.argv[1]) for k in ['G','L','T']})
