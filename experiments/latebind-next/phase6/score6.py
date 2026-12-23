"""Address evaluation. Gold comparisons follow unrestricted decoding."""
from step6 import *
from address import address
from io import BytesIO
PAN=['rect4','last','reverse','diff','first']
def free(z):
    a,b=legal(z.shape[-1])
    best=(z[:,0,a]+z[:,1,b]).argmax(1)
    return np.stack((a[best],b[best]),-1).astype('uint8')
def classify(t,y,places,old,l,r):
    if l<2:return 'special'
    answer=extract(t,l,r)
    if answer==y:return 'ok'
    if answer in places:return 'person'
    if answer in old:return 'yesterday'
    for city in [*places,*old]:
        a,b=address(t,city)
        if a<=r and b>=l:return 'endpoint'
    if any(c in '，。' for c in answer):return 'punctuation'
    return 'other'
def summary(rows,z,pred,k):
    a,b=legal(z.shape[-1])
    out=[]
    missed=Counter()
    ranks=[]
    # Sorting and category labels are post-hoc only. No gold is passed to free().
    for idx,((t,q,y,i,m,s,j,ns,places),f,(l,r)) in enumerate(zip(rows,z,pred,strict=True)):
        l,r=int(l),int(r)
        u=extract(t,l,r)
        loc=[address(t,c) for c in places]
        cityscores=[float(f[0,x]+f[1,v]) for x,v in loc]
        assert y==places[j] and len(set(places))==k
        truth=cityscores[j]
        margin=truth-max(v for h,v in enumerate(cityscores) if h!=j)
        # All present panels use the original yesterday clause.
        old=[t.split('昨天'+n+'在',1)[1][:2] for n in ns]
        cls=classify(t,y,places,old,l,r)
        assert (cls=='ok')==(u==y)
        out.append((u==y,margin>0,u,cls,margin))
    shape=(-1,2,2,k)
    fields=[np.array(x).reshape(shape) for x in zip(*out)]
    correct,win,answer,error,margin=fields
    doc=correct.all(-1);rank=win.all(-1)
    allok=doc.all(-1)
    changed=(answer[...,0]!=answer[...,1]) if k==2 else None
    lost=rank & ~doc
    rec=dict(fail_rank=int((~rank.all(-1)&~allok).sum()),questions=correct.size,em=correct.sum(),docs=doc.size,both=doc.sum(),
        groups=allok.size,all=allok.sum(),rank=rank.sum(),lost=lost.sum(),
        changed=changed.sum() if k==2 else '',changed_n=doc.size if k==2 else '',
        rank_ties=(margin==0).sum(),Gpositive=(margin.mean(-1)>0).sum())
    for label in ['special','person','yesterday','endpoint','punctuation','other']:
        rec[label]=(error==label).sum()
        rec['lost_'+label]=((error==label)&lost[...,None]).sum()
    assert sum(rec[k] for k in ('person','special','yesterday','endpoint','punctuation','other'))==rec['questions']-rec['em']
    return rec,dict(correct=correct,rank=rank,doc=doc,group=allok,error=error,margin=margin,answer=answer)

def examples(u,p,split):
    g,c,b,s,o=factors(u)
    if p=='fit':
        assert split=='dev'
        D=dataset(b,c,'P0')
        return train_rows([D[i] for i in probeidx(D)],'H')
    return list(view(dataset(b,c,split),p))
def summarize(rows,z,pred,p):
    k=size(p)
    rec,arr=summary(rows,z,pred,k)
    counts={key:int(v) if v!='' else v for key,v in rec.items()}
    return counts,arr
def evaluate(w,n,i,split):
    if split=='confirm':
        from freeze6 import verify
        verify(n,w)
        assert i==512
    else:assert split=='dev'
    d=CACHE/n/split
    d.mkdir(exist_ok=True,parents=True)
    u=n.split('-')[0]
    c=codec()
    counts={}
    panels=PAN if split=='confirm' else ['fit']+PAN[:3]
    for p in panels:
        start=time.time()
        rows=examples(u,p,split)
        k=size(p)
        path=d/f'{i}-{p}.npz'
        if path.exists():
            with np.load(path) as f:
                assert str(f['fingerprint'])==fingerprint(w)
                z,pred=f['z'],f['pred']
                assert np.array_equal(free(z),pred)
        else:
            if n.split('-')[1].startswith('Q'):
                from query6 import inference
            else:
                def inference(w,c,part,k,n,verify):
                    z=shared(w,c,[x[:2] for x in part],k)
                    if verify:assert np.array_equal(z,scores(w,'read','mean',c,part))
                    return z
            z=np.concatenate([inference(w,c,rows[j:j+96],k,n,j==0) for j in range(0,len(rows),96)])
            assert np.isfinite(z).all() and z.dtype==np.float32
            pred=free(z)
            save(path,dict(z=z,pred=pred,fingerprint=fingerprint(w)))
        rec,arr=summarize(rows,z,pred,p)
        counts[p]=dict(**rec,seconds=time.time()-start)
    if split=='dev' and '-Q' not in n:
        from geo6 import measure
        measure(w,u,n,i)
    write(OUT/n/f'{split}{i}.json',counts)
