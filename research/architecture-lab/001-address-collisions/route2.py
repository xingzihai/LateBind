"""Exploratory causal hybrid. Flag a near pair isolated from earlier keys.
This vectorized test covers a single window up to 64 writes. No generator label enters route().
"""
from lab import *
from guard import direction
from multiprocessing import Pool
def route(X,Q,V,threshold=1):
    B,T,_=X.shape
    assert T<=64
    G=X@tr(X)
    i=np.arange(T)
    past=i[:,None]>i[None,:]
    neighbors=np.where(past,G,-2.)
    j=neighbors.argmax(-1)
    mx=neighbors.max(-1)
    # Exclude current and matched row from the two "other" maxima
    partner=G[np.arange(B)[:,None],j]
    others=past&(i[None,None,:]!=j[:,:,None])
    runner=np.where(others,np.maximum(G,partner),-2.).max(-1)
    evidence=(mx>.82)&(mx<.97)&(runner<.40)
    use=np.cumsum(evidence,axis=-1)>=threshold
    P=ridge(X,.12)
    def clean(x,causal):
        e=x-P(x,causal)
        r=(e**2).sum(-1,keepdims=True)
        t=.8*np.clip((r-.09)/.08,0.,1.)
        if causal:t*=np.clip((.49-r)/.17,0.,1.)
        return x-t*e
    K=phi(np.where(use[...,None],X,clean(X,True)),2.4)
    D=np.where(use[...,None],direction(X,K,.5),K)
    y=phi(np.where(use[:, -1:,None],Q,clean(Q,False)),2.4)
    E=np.linalg.solve(np.eye(T)+np.tril(K@tr(D),-1),V)
    return (y@tr(D))@E,use

def job(args):
    seed,kind,sd,r=args
    d=draw(seed,48,kind=kind,q=sd,w=sd,r=r)
    X,Q,V,orig,targ,_=d
    rows=[]
    for threshold in (1,2):
        y,flag=route(X,Q,V,threshold)
        ok=(y@tr(V)).argmax(-1)==targ
        rows.append(dict(seed=seed,kind=kind,sd=sd,n=r*r,threshold=threshold,
                         before=flag[:,-2].mean(),after=flag[:,-1].mean(),
                         all=ok.all(-1).mean(),acc=ok.mean(),edit=ok[targ>=r*r].mean()))
    return rows
if __name__=='__main__':
    cases=[('grid',.25,4),('grid',.6,4),('pairs',.05,4),('pairs',.25,4),('pairs',.6,4),('pairs',.25,6),('grid',.6,6),('close',.25,4),('same',.6,4),('iid',.6,4)]
    with Pool(4) as p:
        save('route2.csv',(row for batch in p.imap(job,[(s,*c) for s in range(37101,37113) for c in cases]) for row in batch))
