"""Full-network comparisons use relative infinity norm scaled by tensor peak."""
import sys,io,copy,json
from pathlib import Path as P
from core38 import *
sys.path.insert(0,str(P(__file__).resolve().parent.parent/'V3.7'))
from common import rows,dump
from binding32 import codec
torch.manual_seed(3800)

def compare(x,y):
    diff=(x-y).detach().abs().max().item()
    return [diff,diff/max(x.detach().abs().max().item(),1e-15)]

def kernel(device,dtype):
    d=dict(device=device,dtype=dtype)
    tol=1e-9 if dtype==torch.float64 else 2e-5
    def rand(*size):return torch.randn(*size,**d)
    worst={}
    for post in [False,True]:
        for g in (0.,1e-4,1.5,2.):
            k,q=phi(rand(2,3,67,64),g)
            k[:,5]=0
            v=rand(3,67,128).tanh()
            a,b=torch.rand(2,3,67,**d)
            a[0,19]=0
            a[1]=1
            b[1]=1
            b[:,24]=0
            m=rand(3,128,64)
            args=(k,q,v,a,b,m)
            ref=sequential(*args,post)
            for n in (1,16,32,64):
                diff=max(compare(x,y)[0] for x,y in zip(ref,memory(*args,n,post)))
                assert diff<tol,(n,diff)
                worst[n]=max(diff,worst.get(n,0))
    return worst

def derivatives():
    def x(*s):return torch.randn(*s,dtype=torch.double,requires_grad=True)
    args=(x(1,5,3),x(1,5,3),x(1,5,4),x(1,5),x(1,5),x(1,4,3))
    def f(k,q,v,a,b,m):return memory(phi(k,1.3),phi(q,1.3),v,a.sigmoid(),b.sigmoid(),m,3)
    def sc(a,b,p):return scan(a.sigmoid(),b,p)
    return [torch.autograd.gradcheck(f,args),torch.autograd.gradcheck(sc,(*args[:2],x(1,3)))]

def opt(m):
    return torch.optim.AdamW(m.parameters(),lr=.00065,betas=(.9,.95),weight_decay=.05,fused=True)

def whole(device,dtype):
    tol=1e-9 if dtype==torch.float64 else 2e-5
    m=Core().to(device,dtype)
    m2=copy.deepcopy(m)
    c=codec('data')
    sample=next(rows('sets/train.jsonl'))
    ids,p=c.pair(sample)
    x=torch.tensor([ids[:-1]]*2,device=device)
    y=torch.tensor([ids[1:]]*2,device=device)
    y[:,:p-1]=-100
    x[1,:5]=0
    x[1,24]=0
    x[1,-6:]=0
    y[1,-7:]=-100
    reset=torch.zeros_like(x,dtype=torch.bool)
    reset[1,31]=True
    g=x.new_tensor(1.5,dtype=dtype)
    init=tuple(torch.randn_like(s)*.1 for s in m.initial(2))
    def step(net,optimizer,n,scalar=g):
        optimizer.zero_grad(set_to_none=True)
        z,state=net(x,scalar,init,chunk=n,reset=reset)
        loss=F.cross_entropy(z.flatten(0,1),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        return (z.detach(),loss.detach(),*(s.detach() for s in state))
    o,o2=opt(m),opt(m2)
    start=copy.deepcopy(m.state_dict())
    ref=step(m,o,0)
    fast=step(m2,o2,32)
    result=dict(output=[compare(a,b) for a,b in zip(ref,fast)])
    assert max(u[0] for u in result['output'])<tol
    for name,grad in [('gradient',True),('update',False)]:
        ds={}
        for (key,a),b in zip(m.named_parameters(),m2.parameters()):
            if grad:
                a,b=a.grad,b.grad
                assert a is not None and a.norm()>0 and b.norm()>0,key
            ds[key]=compare(a,b)
        result[name]={k:max(ds.items(),key=lambda kv:kv[1][j]) for j,k in enumerate(('absolute','relative'))}
        if not grad and dtype==torch.float32:
            key=result[name]['absolute'][0]
            p1,p2=dict(m.named_parameters())[key],dict(m2.named_parameters())[key]
            index=(p1-p2).abs().flatten().argmax()
            grads=[p.grad.flatten()[index].item() for p in [p1,p2]]
            predicted=[.00065*z/(abs(z)+1e-8) for z in grads]
            err=sum((a.detach()-b.detach()).square().sum() for a,b in zip(m.parameters(),m2.parameters()))
            delta=sum((a.detach()-start[k]).square().sum() for k,a in m.named_parameters())
            result['adam_check']=dict(grads=grads,predicted=abs(predicted[0]-predicted[1]),
                step_relative_l2=float((err/delta).sqrt()),exceed=sum(int(((a-b).abs()>tol).sum()) for a,b in zip(m.parameters(),m2.parameters())))
            print(result,flush=True)
            assert result['adam_check']['step_relative_l2']<.001
            assert abs(result['adam_check']['predicted']-ds[key][0])<1e-7
        else:assert result[name]['absolute'][1][0]<tol,result[name]
    result['gate_grad_norms']=m.ctrl.weight.grad.norm(dim=1).tolist()
    assert min(result['gate_grad_norms'])>0
    buf=io.BytesIO()
    torch.save((m2.state_dict(),o2.state_dict()),buf)
    buf.seek(0)
    net,optim=torch.load(buf,weights_only=True,map_location=device)
    m.load_state_dict(net)
    o.load_state_dict(optim)
    r1=step(m,o,32,2.)
    r2=step(m2,o2,32,2.)
    result['reload']=max(compare(a,b)[0] for a,b in zip((*r1,*m.parameters()),(*r2,*m2.parameters())))
    assert result['reload']==0
    with torch.no_grad():
        z,end=m(x,2.,reset=reset)
        alt=x.clone()
        alt[:,p:]=11
        result['causal']=compare(z[:,:p],m(alt,2.,reset=reset)[0][:,:p])[0]
        assert result['causal']==0
        prefix,state=m(x[:,:p],2.,reset=reset[:,:p])
        parts=[prefix]
        for t in range(p,x.size(1)):
            logits,state=m(x[:,t:t+1],2.,state)
            parts.append(logits)
        result['decode']=compare(z,torch.cat(parts,1))
        result['end']=max(compare(a,b)[0] for a,b in zip(end,state))
        single,clean=m(x[1:2,31:-6],2.)
        result['reset']=compare(single,z[1:2,31:-6])
        result['pad']=max(compare(a,b[1:])[0] for a,b in zip(clean,end))
        replaced=tuple(torch.cat((s[:1],torch.zeros_like(s[:1])),0) for s in state)
        new,st=m(x[:,:40],2.,replaced)
        result['replace']=compare(new[1:],m(x[1:,:40],2.)[0])
        nonpad=x[1,:31]!=0
        result['internal_pad']=compare(m(x[1:2,:31][:,nonpad],2.)[0],z[1:2,:31][:,nonpad])
        result['g_effect']=compare(m(x,0.)[0],m(x,2.)[0])[0]
        assert result['g_effect']>1e-4
        for key in ['decode','reset','replace','internal_pad']:assert result[key][0]<tol,result
        assert max(result['end'],result['pad'])<tol
    return result

if __name__=='__main__':
    device=sys.argv[1]
    torch.backends.cuda.matmul.allow_tf32=False
    res=dict(device=device,torch=str(torch.__version__))
    if device=='cpu':res['gradcheck']=derivatives()
    else:res.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda)
    for dtype in ([torch.float64,torch.float32] if device=='cpu' else [torch.float32]):
        res[str(dtype)]=dict(kernel=kernel(device,dtype),whole=whole(device,dtype))
        print(res,flush=True)
    dump('validation-'+device+'.json',res)
