"""Paired synthetic address experiments, no pretrained weights."""
import numpy as np
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def n(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
def tr(x):return x.swapaxes(-1,-2)
def phi(x,g):
    z=n(x)
    return n(np.sin(g*np.sqrt(x.shape[-1])*z)) if g else z
def draw(seed,B=64,r=4,kind='grid',q=.25,w=.6,m=1,initial=0.,gap=0):
    rng=np.random.default_rng(seed)
    N=r*r
    A,Bt=rng.normal(size=(2,B,N,32))
    i,j=np.divmod(np.arange(N),r)
    X=np.concatenate((A[:,i],Bt[:,j]),axis=-1)
    if kind=='iid':X=np.concatenate((A,Bt),axis=-1)
    if kind=='same':X=np.concatenate((A,np.repeat(Bt[:,:1],N,axis=1)),axis=-1)
    if kind=='close':X=.30*X+np.sqrt(.91)*rng.normal(size=(B,1,64))
    if kind=='pairs':
        T=rng.normal(size=(B,N//2,64))
        X=np.repeat(T,2,axis=1)*np.sqrt(.9)+np.sqrt(.1)*rng.normal(size=(B,N,64))
    if kind=='twins':X[:,1]=X[:,0]
    if kind=='manifold':
        X=rng.normal(size=(B,N,8))@np.linalg.qr(rng.normal(size=(64,8)))[0].T*np.sqrt(8)
    if kind=='nonlinear':X=np.sin(X*1.3)/.696
    X=X@np.linalg.qr(rng.normal(size=(64,64)))[0]
    Y=X+q*rng.normal(size=X.shape)
    prev=X+initial*rng.normal(size=X.shape)
    ids=np.arange(B)[:,None]
    order=rng.permuted(np.broadcast_to(np.arange(N),(B,N)),axis=1)
    choice=rng.permuted(np.broadcast_to(np.arange(N),(B,N)),axis=1)[:,:m]
    written=X[ids,choice]+w*rng.normal(size=(B,m,64))
    W=np.concatenate((prev[ids,order],rng.normal(size=(B,gap,64)),written),axis=1)
    V=n(rng.normal(size=(B,N+gap+m,128)))
    orig=order.argsort(-1)
    targets=orig.copy()
    targets[ids,choice]=N+gap+np.arange(m)
    expand=np.linalg.qr(rng.normal(size=(128,64)))[0].T
    return n(W),n(Y),V,orig,targets,expand

def ridge(X,lam):
    # strict prefix operator on all rows X, and end-of-stream on queries
    G=X@tr(X)
    H=np.linalg.cholesky(G+lam*np.eye(G.shape[-1],dtype=X.dtype))
    U=np.linalg.solve(H,X)
    def project(Y,causal):
        A=Y@tr(U)
        if causal:A=np.tril(A,-1)
        return A@U
    return project

def shrink(X,P,causal,mode):
    if mode=='plain':return X
    z=P(X,causal)
    if mode in ('nov','nov2','nov3','nov4','nov5','nov6','nov7'):
        # exclude innovations. On a read there is no insertion
        residual=((X-z)**2).sum(-1,keepdims=True)
        if mode in ('nov2','nov3','nov5','nov6','nov7'):
            z=z+P(X-z,causal)
        if mode=='nov3':
            z=3*P(z,causal)-2*P(P(z,causal),causal)
        if mode=='nov7':
            z=z+P(X-z,causal)
        t=(np.clip((.49-residual)/.17,0.,1.) if causal or mode=='nov6' else 1.)
        if mode=='nov4':t=t*.8
        if mode=='nov5':t=t*.85
        return n(X+t*(z-X))
    if mode in ('smooth','soft'):
        z=3*P(z,causal)-2*P(P(z,causal),causal)
    if mode=='hardread' and not causal:return n(z)
    s=(z*X).sum(-1,keepdims=True)
    t=np.clip((s-.32)/.3,0.,1.)
    t=t*t*(3-2*t)
    if mode=='soft':t=.9*t
    return n(X+t*(z-X))

def evaluate(data,mode='plain',g=2.,lam=.05,ia=0.,width=64,side='both',anchor=0.,**kw):
    X,Y,V,orig,targ,E=data
    B,N=orig.shape
    length=X.shape[1]
    if anchor:
        b=X[:,:1]
        def subtract(t):return n(t-anchor*(t@tr(b))*b)
        X,Y=subtract(X),subtract(Y)
    cut=length-int((targ[0]>=N).sum())
    prior=Y
    if mode=='recent':
        def snap(Z,bank,causal):
            a=Z@tr(bank)
            diff=np.arange(a.shape[-1])[None,:]-np.arange(a.shape[-2])[:,None]
            if causal:a=np.where((diff<0)&(diff>=-64),a,-2)
            d=a.argmax(-1)
            return np.where(a.max(-1,keepdims=True)>.75,bank[np.arange(B)[:,None],d],Z)
        prior=snap(Y,X[:,max(0,cut-64):cut],False)
        Y=snap(Y,X[:,-64:],False)
        X=snap(X,X,True)
    elif mode!='plain':
        P=ridge(X,lam)
        if side!='write':
            prior=shrink(Y,ridge(X[:,:cut],lam),False,mode)
            Y=shrink(Y,P,False,mode)
        if side!='read':X=shrink(X,P,True,mode)
    if width!=64:
        X,Y,prior=X@E[:,:width],Y@E[:,:width],prior@E[:,:width]
    K,Q=phi(X,g),phi(Y,g)
    if ia:
        R=K-ridge(K,ia)(K,True)
        D=R/np.maximum((K*R).sum(-1,keepdims=True),1e-10)
    else:D=K
    # E=(I+strict(K D^T))^-1 V
    L=np.eye(length)+np.tril(K@tr(D),-1)
    coeff=np.linalg.solve(L,V)
    scores=Q@tr(D)
    before=(phi(prior,g)@tr(D[:,:cut]))@coeff[:,:cut]
    after=scores@coeff
    pre=(before@tr(V[:,:cut])).argmax(-1)==orig
    out=(after@tr(V)).argmax(-1)
    ok=out==targ
    ed=targ>=N
    keep=~ed
    target=V[np.arange(B)[:,None],targ]
    return dict(pre=pre.all(-1).mean(),joint=(pre.all(-1)&ok.all(-1)).mean(),all=ok.all(-1).mean(),
                edit=ok[ed].mean(),stale=(out[ed]==orig[ed]).mean(),keep=ok[keep].mean(),acc=ok.mean(),
                damage=(pre&keep&~ok).sum(),at_risk=(pre&keep).sum(),drift=(((after-before)**2).sum(-1))[keep].mean(),
                mse=((after-target)**2).sum(-1).mean(),wnorm=np.linalg.norm(D,axis=-1).max())
def save(name,rows):
    with open(ROOT/name,'w',newline='') as f:
        for i,row in enumerate(rows):
            if i==0:
                w=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                w.writeheader()
            w.writerow(row)
def pilot():
    for kind in ('grid','iid','close','same','pairs','manifold'):
        for st in (0.,.15):
            data=draw(107,128,kind=kind,q=.6,w=.6,initial=st)
            for lab,opt in [('lin',{'g':0}),('s2',{}),('ia',{'ia':.2}),('ar',{'anchor':.92}),('r',{'mode':'ridge'}),('rs',{'mode':'smooth','lam':.2}),('rsi',{'mode':'smooth','lam':.2,'ia':.2}),('r25',{'mode':'ridge','g':2.5}),('r25ia',{'mode':'ridge','g':2.5,'ia':.2}),('wide',{'width':96})]:
                yield dict(kind=kind,initial=st,model=lab,**evaluate(data,**opt))
if __name__=='__main__':save('pilot.csv',pilot())
