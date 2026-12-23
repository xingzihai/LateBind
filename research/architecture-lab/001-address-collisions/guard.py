"""A causal budgeted single-neighbour guard. A raw key window W=64; no cached values."""
from lab import *
from multiprocessing import Pool
def direction(X,K,cap):
    T=K.shape[1]
    i=np.arange(T)
    valid=(i[:,None]>i[None,:])&(i[:,None]-i[None,:]<=64)
    other=valid&((X@tr(X))<.97)
    sim=(K@tr(K))
    ab=np.where(other,abs(sim),-1.)
    idx=ab.argmax(-1)
    c=K[np.arange(len(K))[:,None],idx]
    rho=(K*c).sum(-1,keepdims=True)
    y=c-rho*K
    l=np.linalg.norm(y,axis=-1,keepdims=True)
    coef=np.minimum(abs(rho)/np.maximum(l,1e-10),cap)*np.sign(rho)
    keep=other.any(-1)[...,None]
    return K-keep*coef*n(y)
def calc(data,g,cap):
    X,Q,V,orig,targ,_=data
    K,Q=phi(X,g),phi(Q,g)
    D=direction(X,K,cap)
    assert np.max(abs((K*D).sum(-1)-1))<1e-8
    assert np.max(np.linalg.norm(D,axis=-1))<=np.sqrt(1+cap**2)+1e-8
    E=np.linalg.solve(np.eye(K.shape[1])+np.tril(K@tr(D),-1),V)
    cut=orig.shape[-1]
    scores=Q@tr(D)
    old=(scores[:,:,:cut]@E[:,:cut]@tr(V[:,:cut])).argmax(-1)==orig
    out=(scores@E@tr(V)).argmax(-1)
    ok=out==targ
    ed=targ>=cut
    return dict(all=ok.all(-1).mean(),edit=ok[ed].mean(),acc=ok.mean(),keep=ok[~ed].mean(),
                joint=(old.all(-1)&ok.all(-1)).mean(),wnorm=np.linalg.norm(D,axis=-1).max())
def job(arg):
    s,kind,sd=arg
    data=draw(s,48,kind=kind,q=sd,w=sd)
    out=[]
    for g in (0.,2.4):
        for model,cap in [('base',0.),('b05',.5),('b1',1.),('b3',3.),('ia',None),('ia02',None)]:
            row=calc(data,g,cap) if cap!=None else evaluate(data,g=g,ia=.2 if model=='ia' else .02)
            out.append(dict(seed=s,kind=kind,sd=sd,g=g,model=model,**{k:row[k] for k in ('all','acc','joint','edit','keep','wnorm')}))
    return out
if __name__=='__main__':
    with Pool(4) as p:
        save('guard.csv',(z for batch in p.imap(job,[(s,k,t) for s in range(19601,19609) for k in ('pairs','grid','close') for t in (0.,.05,.25,.6)]) for z in batch))
