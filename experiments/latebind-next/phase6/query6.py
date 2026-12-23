"""Contingent intervention only. No gold metadata enters the second path."""
from step6 import *
from net import encode,norm_grad,recurrent_grad,outer,linear
from address import inputs
from tokenizer import Q,A
from functools import lru_cache
SCALE=1.25**-.5
@lru_cache(None)
def variants():
    c=codec()
    return np.array([[Q]+c.encode(ask('某人',t))+[A] for t in range(2)])
def second(b,arm):
    x,l,end=b
    assert (l==l[0]).all() and (end==x.shape[1]-1).all()
    z=x[:,l[0]:].copy()
    assert z.shape[1]==9 and (z[:,0]==Q).all() and (z[:,-1]==A).all()
    assert arm in ('Q1','Q2')
    if arm=='Q2':
        v=variants()
        typ=(z[:,1]==v[1,1]).astype(int)
        assert all(np.array_equal(np.delete(r,[1+2*t,2+2*t]),np.delete(v[t],[1+2*t,2+2*t])) for r,t in zip(z,typ))
        z=v[typ]
    return z
def back(w,x,ca0,g,cfg):
    last,layers=ca0
    grad={}
    g,grad['final']=norm_grad(last,g)
    for i in reversed(range(cfg['layers'])):
        j=str(i)
        n,ca,cm,y,u,cb,z,v,gate,r=layers.pop()
        grad[j+'R']=outer(r,g)
        dr=linear(g,w[j+'R'].T)
        dz=dr*v*gate*(1+z*(1-gate))
        dv=dr*z*gate
        gw=np.concatenate([dz,dv],-1)
        grad[j+'G']=outer(u,gw)
        gu,grad[j+'b']=norm_grad(cb,linear(gw,w[j+'G'].T))
        g+=gu
        grad[j+'O']=outer(y,g)
        dy=linear(g,w[j+'O'].T)
        ds=recurrent_grad(cm,dy)
        grad[j+'W']=outer(n,ds)
        gn,grad[j+'a']=norm_grad(ca,linear(ds,w[j+'W'].T))
        g+=gn
    grad['E']=np.zeros_like(w['E'])
    np.add.at(grad['E'],x,g)

    return grad
def two(w,b,z,targets,cfg=CFG):
    x,l,final=b
    h,ca=encode(w,'read',x,np.zeros_like(x),cfg,True)
    h2,cb=encode(w,'read',z,np.zeros_like(z),cfg,True)
    B,T,D=h.shape
    L=l[0]
    q=(h[:,-1]+.5*h2[:,-1])*SCALE
    k=(q@w['span']).reshape(B,2,D)
    idx=np.arange(L)
    addr=idx+(idx>=2)
    keys=.5*(h[:,:L]+h[:,addr])
    logits=k@keys.swapaxes(1,2)*D**-.5
    logits-=logits.max(-1,keepdims=True)
    prob=np.exp(logits)
    denom=prob.sum(-1,keepdims=True)
    at=np.arange(B)[:,None],np.arange(2)[None,:],targets
    loss=(np.log(denom[:,:,0])-logits[at]).sum(dtype='d')
    dl=prob/denom
    dl[at]-=1
    dl*=D**-.5
    dk=(dl@keys).reshape(B,-1)

    dq=(dk@w['span'].T)*SCALE
    g=np.zeros_like(h)
    g2=np.zeros_like(h2)
    d=.5*(dl.swapaxes(1,2)@k)
    g[:,:L]+=d
    g[:,addr]+=d
    g[:,-1]+=dq
    g2[:,-1]=.5*dq
    grad=back(w,x,ca,g,cfg)
    for key,v in back(w,z,cb,g2,cfg).items():grad[key]+=v
    grad['span']=q.T@dk
    return loss,grad
def step_query(S,b,y,i,a):
    tick=time.perf_counter()
    z=second(b,a)
    loss,g=two(S[0],b,z,y)
    lr=lr_at(i,512,.0008)
    gn=adam(*S,g,y.size,i,lr)
    assert np.isfinite(loss+gn)
    return dict(step=i,lr=lr,loss=float(loss/y.size),gn=gn,batch=hashbatch((*b,y)),second=hashbatch([z]),positions=int(b[0].size),
        extra_positions=z.size,labels=y.size,seconds=time.perf_counter()-tick,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
from net import norm,linear,sigmoid,CFG
from address import inputs
def branch(w,codec,pairs,copies,alpha=.5):
    x,l,last=inputs(codec,pairs)
    batch,width=x.shape
    assert np.all(l==l[0]) and batch%copies==0 and np.all(last==width-1)
    t=l[0]+1
    n=batch//copies
    pre=x[::copies,:t]
    assert np.array_equal(x[:,:t],pre.repeat(copies,axis=0))
    boundary=pre.size
    d=CFG['width']
    h=w['E'][np.r_[pre.ravel(),x[:,t:].ravel()]]
    for j in map(str,range(CFG['layers'])):
        a,b,v=np.split(linear(norm(h,w[j+'a'])[0],w[j+'W']),3,-1)
        a=sigmoid(a)
        init=(1-a)*np.tanh(v)
        out=np.zeros_like(init)
        for count,part in [(n,slice(0,boundary)),(batch,slice(boundary,None))]:
            u=init[part].reshape(count,-1,d)
            r=a[part].reshape(count,-1,d)
            y=out[part].reshape(count,-1,d)
            if part.start:
                y[:,0]=end.repeat(copies,axis=0)
                u[:,0]+=r[:,0]*y[:,0]
            for k in range(1,u.shape[1]):
                y[:,k]=u[:,k-1]
                u[:,k]+=r[:,k]*y[:,k]
            end=u[:,-1]
        h=h+linear(sigmoid(b)*out,w[j+'O'])
        z,v=np.split(linear(norm(h,w[j+'b'])[0],w[j+'G']),2,-1)
        h=h+linear((sigmoid(z)*z)*v,w[j+'R'])
    h=norm(h,w['final'])[0]
    prefix=h[:boundary].reshape(n,t,d)
    query=h[boundary:].reshape(batch,-1,d)[:,-1]
    keys=(prefix[:,:-1]*alpha+prefix[:,np.arange(t-1)+(np.arange(t-1)>=2)]*(1-alpha))

    return keys.repeat(copies,axis=0),query
def inference(w,c,part,k,n,verify):
    pairs=[r[:2] for r in part]
    keys,q=branch(w,c,pairs,k)
    z=second(inputs(c,pairs),n.split('-')[1])
    q2=encode(w,'read',z,np.zeros_like(z))[0][:,-1]
    if verify:
        ref,h,_,_=hidden(w,'read','mean',c,part)
        assert np.array_equal(ref,keys) and np.array_equal(h,q)
    query=(q+.5*q2)*SCALE
    return ((query@w['span']).reshape(len(q),2,256)@keys.swapaxes(1,2))/16
def derivative(mode='read'):
    cfg=dict(CFG,width=8,layers=2,vocab=24,heads=2,ff=16)
    w=model(mode,cfg,np.float64)
    batch=np.array([[1,3,9,11,4,15,5,0],[1,3,10,11,12,4,16,5]]),np.array([4,5]),np.array([6,7])
    y=np.array([[2,3],[1,1]])
    _,g=two(w,batch,batch[0][:,5:],y,cfg)
    peak=0.
    for name,z in g.items():
        pos=np.unravel_index(np.argmax(abs(z)),z.shape)
        old=w[name][pos]
        a=[]
        for sign in (1,-1):
            w[name][pos]=old+sign*1e-6
            a.append(two(w,batch,batch[0][:,5:],y,cfg)[0])
        w[name][pos]=old
        e=abs((a[0]-a[1])/2e-6-z[pos])/max(1.,abs(z[pos]))
        peak=max(peak,float(e))
    assert peak<1e-5
    return peak


if __name__=='__main__':
    assert readj(REP/'gate.json')['triggered'] and not (REP/'freeze.json').exists()
    print(derivative())
    from train6 import tier
    tier(1,1,['Q1','Q2'],int(sys.argv[1]))
