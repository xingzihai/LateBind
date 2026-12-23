from lab import *
from multiprocessing import Pool
def worker(p):
    s,st=p
    data=draw(362,64,kind=s,q=.6,w=.6,initial=st)
    rows=[]
    for mode in ('nov','nov2','nov3','nov4','nov5','nov7'):
        for g in (2.,2.4):
            for l in (.03,.12):
                rows.append(dict(kind=s,initial=st,model=mode+'-'+str(g)+'-'+str(l),**evaluate(data,mode=mode,lam=l,g=g)))
    return rows
if __name__=='__main__':
    with Pool(4) as pool:
        save('explore.csv',(z for a in pool.map(worker,[(k,t) for k in ('grid','same','iid','manifold') for t in (0.,.15)]) for z in a))
