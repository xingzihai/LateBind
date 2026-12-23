"""Extra control. Delta memory vs same byte budget explicit upsert table. No identity labels used by either memory."""
import numpy as np
from lab import draw,tr,save
from band import lift
from multiprocessing import Pool
def explicit(data,tau):
    X,Q,V,orig,targ,_=data
    B,T,_=X.shape
    # At most 64 slots. New inserts beyond that evict FIFO.
    # reuse the original address on a hit. Keep value indices only to save compute in simulation.
    U=np.zeros((B,64,64))
    tag=np.full((B,64),-1)
    pointer=np.zeros(B,dtype=int)
    ix=np.arange(B)
    for i in range(T):
        sim=(U@X[:,i,:,None])[...,0]
        best=sim.argmax(-1)
        novel=sim.max(-1)<tau
        dest=np.where(novel,pointer,best)
        U[ix[novel],dest[novel]]=X[novel,i]
        tag[ix,dest]=i
        pointer=(pointer+novel)%64
    idx=np.where(tag[:,None,:]<0,-np.inf,Q@tr(U)).argmax(-1)
    return tag[ix[:,None],idx]
def filtered(data,mode):
    x,q,V,orig,targ,_=data
    g=2.4 if mode!='core20' else 2.
    use={'pre24':True,'band24':'band'}.get(mode,False)
    K,Q,_=lift(x,q,g,use)
    Z=np.linalg.solve(np.eye(K.shape[1])+np.tril(K@tr(K),-1),V)
    return ((Q@tr(K))@Z@tr(V)).argmax(-1)
def row(args):
    s,c,opt=args
    data=draw(s,48,**dict(dict(q=.60,w=.60),**opt))
    t=data[4]
    old=data[3]
    ed=t>=old.shape[1]
    for m in ('core20','core24','pre24','band24',.70,.76,.82,.88):
        out=filtered(data,m) if isinstance(m,str) else explicit(data,m)
        ok=out==t
        yield dict(condition=c,seed=s,model=m,all=ok.all(-1).mean(),acc=ok.mean(),edit=ok[ed].mean(),keep=ok[~ed].mean(),stale=(out[ed]==old[ed]).mean())
def job(a):return list(row(a))
if __name__=='__main__':
    cases={'grid':{},'clean':dict(w=.25,q=.25),'same':dict(kind='same'),'pairs':dict(kind='pairs'),'pairlow':dict(kind='pairs',q=.05,w=.05),'contaminated':dict(initial=.35),'gap64':dict(gap=64),'4edit':dict(m=4),'grid36':dict(r=6),'iid':dict(kind='iid')}
    with Pool(4) as p:
        save('front.csv',(r for batch in p.imap(job,[(s,c,opt) for s in range(19401,19409) for c,opt in cases.items()]) for r in batch))
