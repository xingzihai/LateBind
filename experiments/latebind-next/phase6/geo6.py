"""Matched, equal-length development interventions. Never changes training."""
from score6 import *
def cos(x,y):
    den=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    assert (den>0).all()
    return (x*y).sum(-1)/den
def spectrum(x):
    x=x.reshape(-1,256).astype('d')
    s=np.linalg.svd(x-x.mean(0),compute_uv=False)
    t=s@s
    return dict(s=s.tolist(),pr=float(t*t/((s*s)@(s*s))) if t else None)
def mean(x):return float(np.mean(x,dtype='d'))
def measure(w,u,n,i):
    g,c,b,s,o=factors(u)
    D=dataset(b,c,'dev')
    cells=defaultdict(list)
    for j,d in enumerate(D):cells[tuple(sorted(rect(d['anchor'])))].append(j)
    rng=random.Random(6900+b)
    sel=[j for cell in sorted(cells) for j in rng.sample(cells[cell],8)]
    assert len(sel)==32
    rows=[]
    for j in sel:
        d=D[j]
        t,ns,here=story(d,'rect4',0,0)
        for a in range(4):
            alt,ns2,h2=story(d,'rect4',0,1)
            swap={ns[v]:ns[v^1] for v in range(4)}
            changed=''.join(swap.get(t[l:l+2],t[l]) if t[l-1:l+1] not in swap else '' for l in range(len(t)))
            assert len(changed)==len(t) and all(changed.index(x)==t.index(swap[x]) for x in ns)
            for body,q,loc in [(t,ask(ns[a]),here),(t,ask(ns[a],1),here),(alt,ask(ns[a]),h2),(changed,ask(swap[ns[a]]),here)]:
                rows.append((body,q,loc,a))
    cdc=codec()
    K=[];Q=[]
    for j in range(0,len(rows),64):
        part=rows[j:j+64]
        k,q,l,h=hidden(w,'read','mean',cdc,part)
        Q.append((q@w['span']).reshape(-1,2,256))
        K.append(np.stack([x[[address(r[0],v) for v in r[2]]] for x,r in zip(k,part)]))
    K=np.concatenate(K).reshape(32,4,4,4,2,256)
    Q=np.concatenate(Q).reshape(32,4,4,2,256)
    result={}
    for a in [0,1]:
        q=Q[:,:,:,a]
        keys=K[:,:,:,:,a]
        qt=q[:,:,0]
        ks=keys[:,0,0]
        assert np.array_equal(ks,keys[:,1,0])
        raw=qt@ks.swapaxes(-1,-2)/16
        sim=cos(qt[:,:,None,:],ks[:,None,:,:])
        def margin(x):
            return np.diagonal(x,axis1=1,axis2=2)-np.where(np.eye(4,dtype=bool),-np.inf,x).max(-1)
        def stat(x):
            d=np.diagonal(x,axis1=1,axis2=2)
            return dict(gold=mean(d),margin=mean(margin(x)),positive=mean(margin(x)>0))
        def compare(x):
            return {label:mean(cos(x,x[:,np.arange(4)^j])) for j,label in [(1,'same_first'),(2,'same_last'),(3,'different')]}
        result[['start','end'][a]]=dict(q=spectrum(qt),k=spectrum(ks),qn=mean(np.linalg.norm(qt,axis=-1)),
           kn=mean(np.linalg.norm(ks,axis=-1)),query=compare(qt),evidence=compare(ks),
           rephrase=mean(cos(qt,q[:,:,1])),city_q=mean(cos(qt,q[:,:,2])),
           rename_q=mean(cos(qt,q[:,:,3])),city_k=mean(cos(ks,keys[:,0,2])),
           rename_k=mean(cos(ks,keys[:,0,3])),raw=stat(raw),cos=stat(sim))
        if a==0:joint=raw.copy()
        else:joint+=raw
    result.update(joint=stat(joint),sample=sel)
    write(OUT/n/f'geo{i}.json',result)
