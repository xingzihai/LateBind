"""CPU reference for the four matched models. No external autograd runtime.
Axes B,T,D. All parameters are trainable. Forward and backward use the same
segmentation. Training uses FP32; tiny derivative tests use FP64.
"""
from pathlib import Path
import json
import numpy as np
from common import ROOT
CFG=json.loads((ROOT/'next.json').read_text())

def init(mode,seed,cfg=CFG,dtype=np.float32):
    rng=np.random.default_rng(seed)
    D,L,V,F=map(cfg.get,('width','layers','vocab','ff'))
    def weight(m,n,std): return (rng.standard_normal((m,n))*std).astype(dtype)
    w={'E':weight(V,D,.02),'final':np.ones(D,dtype)}
    assert mode in cfg['models']
    for i in range(L):
        for name,m,n,scale in [('W',D,3*D,1),('O',D,D,(2*L)**-.5),
                               ('G',D,2*F,1),('R',F,D,(2*L)**-.5)]:
            w[str(i)+name]=weight(m,n,scale*m**-.5)
        for name in ('a','b'): w[str(i)+name]=np.ones(D,dtype)
    return w

def norm(x,gain):
    inv=1/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)
    z=x*inv
    return z*gain,(z,inv,gain)

def norm_grad(cache,dy):
    z,inv,gain=cache
    dz=dy*gain
    return (dz-z*np.mean(dz*z,axis=-1,keepdims=True))*inv,(dy*z).sum((0,1))

def sigmoid(z):
    return 1/(1+np.exp(-z))

def linear(x,w):
    return (x.reshape(-1,x.shape[-1])@w).reshape(*x.shape[:-1],-1)

def outer(x,dy):
    return x.reshape(-1,x.shape[-1]).T@dy.reshape(-1,dy.shape[-1])

def rotate(z,inverse=False):
    t,d=z.shape[-2:]
    angles=np.outer(np.arange(t),10000.**(-np.arange(0,d,2)/d))
    if inverse: angles=-angles
    c,s=np.cos(angles).astype(z.dtype),np.sin(angles).astype(z.dtype)
    y=np.empty_like(z)
    x0,x1=z[...,0::2],z[...,1::2]
    y[...,0::2]=x0*c-x1*s
    y[...,1::2]=x0*s+x1*c
    return y

def attend(raw,mask,heads):
    B,T,R=raw.shape
    d=R//(3*heads)
    q,k,v=raw.reshape(B,T,3,heads,d).transpose(2,0,3,1,4)
    q,k=rotate(q),rotate(k)
    a=(q@k.swapaxes(-2,-1))*d**-.5
    a+=mask
    a-=a.max(-1,keepdims=True)
    np.exp(a,out=a)
    a/=a.sum(-1,keepdims=True)
    y=(a@v).transpose(0,2,1,3).reshape(B,T,-1)
    return y,(q,k,v,a)

def attend_grad(cache,dy):
    q,k,v,a=cache
    B,H,T,d=q.shape
    g=dy.reshape(B,T,H,d).transpose(0,2,1,3)
    dv=a.swapaxes(-1,-2)@g
    da=g@v.swapaxes(-2,-1)
    ds=a*(da-(da*a).sum(-1,keepdims=True))*d**-.5
    dq=rotate(ds@k,True)
    dk=rotate(ds.swapaxes(-2,-1)@q,True)
    return np.stack([dq,dk,dv],axis=2).transpose(0,3,2,1,4).reshape(B,T,-1)

def masks(doc,lags,dtype):
    B,T=doc.shape
    if not lags:
        blocked=(doc[:,:,None]!=doc[:,None,:])|np.triu(np.ones((T,T),bool),1)
        return np.where(blocked[:,None],-np.inf,0).astype(dtype)
    return [(d,(doc[:,d:]==doc[:,:-d])[...,None]) for d in lags]

def recurrent(raw,mask,post):
    a,b,v=np.split(raw,3,-1)
    a,b,v=sigmoid(a),sigmoid(b),np.tanh(v)
    B,T,D=a.shape
    H=D//len(mask)
    h=(1-a)*v
    old=np.zeros_like(v)
    for j,(d,valid) in enumerate(mask):
        s=slice(j*H,(j+1)*H)
        # A step of size d has d independent residue classes.
        for t in range(d,T,d):
            n=min(d,T-t)
            u=(slice(None),slice(t,t+n),s)
            old[u]=h[:,t-d:t-d+n,s]*valid[:,t-d:t-d+n]
            h[u]+=a[u]*old[u]
    return b*(h if post else old),(a,b,v,h,old,mask,post)

def recurrent_grad(cache,dy):
    a,b,v,h,old,mask,post=cache
    B,T,D=h.shape
    H=D//len(mask)
    db=dy*(h if post else old)*b*(1-b)
    direct=dy*b
    dh=direct.copy() if post else np.zeros_like(v)
    for j,(d,valid) in enumerate(mask):
        s=slice(j*H,(j+1)*H)
        for t in reversed(range(d,T,d)):
            n=min(d,T-t)
            u=(slice(None),slice(t,t+n),s)
            g=dh[u]*a[u]
            if not post: g+=direct[u]
            dh[:,t-d:t-d+n,s]+=g*valid[:,t-d:t-d+n]
    da=dh*(old-v)*a*(1-a)
    dv=dh*(1-a)*(1-v*v)
    return np.concatenate([da,db,dv],axis=-1)

def encode(w,mode,x,doc,cfg=CFG,train=False):
    h=w['E'][x]
    mask=masks(doc,cfg['models'][mode],h.dtype)
    layers=[]
    for i in range(cfg['layers']):
        j=str(i)
        n,ca=norm(h,w[j+'a'])
        raw=linear(n,w[j+'W'])
        if mode=='attention': y,cm=attend(raw,mask,cfg['heads'])
        else: y,cm=recurrent(raw,mask,mode=='post')
        h=h+linear(y,w[j+'O'])
        u,cb=norm(h,w[j+'b'])
        z,v=np.split(linear(u,w[j+'G']),2,-1)
        gate=sigmoid(z)
        r=(gate*z)*v
        h=h+linear(r,w[j+'R'])
        if train: layers.append((n,ca,cm,y,u,cb,z,v,gate,r))
    h,last=norm(h,w['final'])
    return h,(last,layers)

def objective(w,mode,batch,cfg=CFG,back=True):
    x,y,doc=batch.transpose(2,0,1)
    h,(last,layers)=encode(w,mode,x,doc,cfg,back)
    valid=y>=0
    labels=y[valid]
    n=len(labels)
    if not n: raise ValueError('no labels')
    hidden=h[valid]
    scores=hidden@w['E'].T
    idx=np.arange(n)
    hits=int(np.sum(scores.argmax(1)==labels))
    scores-=scores.max(1,keepdims=True)
    correct=scores[idx,labels]
    np.exp(scores,out=scores)
    total=scores.sum(1,keepdims=True)
    loss=float((np.log(total[:,0])-correct).sum(dtype='d'))
    if not back: return loss,n,hits
    # Gradients of summed NLL. Normalize once across the entire update.
    scores/=total
    scores[idx,labels]-=1
    grad={'E':scores.T@hidden}
    g=np.zeros_like(h)
    g[valid]=scores@w['E']
    del scores
    g,grad['final']=norm_grad(last,g)
    for i in reversed(range(len(layers))):
        j=str(i)
        a,ca,cm,ym,u,cb,z,v,gate,r=layers.pop()
        grad[j+'R']=outer(r,g)
        dr=linear(g,w[j+'R'].T)
        dz=dr*v*gate*(1+z*(1-gate))
        dv=dr*z*gate
        gw=np.concatenate([dz,dv],-1)
        grad[j+'G']=outer(u,gw)
        gu,grad[j+'b']=norm_grad(cb,linear(gw,w[j+'G'].T))
        g+=gu
        grad[j+'O']=outer(ym,g)
        dy=linear(g,w[j+'O'].T)
        ds=attend_grad(cm,dy) if mode=='attention' else recurrent_grad(cm,dy)
        grad[j+'W']=outer(a,ds)
        gn,grad[j+'a']=norm_grad(ca,linear(ds,w[j+'W'].T))
        g+=gn
    np.add.at(grad['E'],x,g)
    return loss,n,hits,grad
