"""Fixed-step evaluation. Endpoint logits and decoded addresses are retained without rounding."""
from train5 import *
from address import address
from io import BytesIO
from functools import lru_cache
from collections import Counter
from concurrent.futures import as_completed

STAGES=['last','rect4']
def eval_panels(n,i,split):
    total=info(n)[3]
    if split=='confirm':
        assert i==total
        return PAN
    assert split=='dev'
    return (PAN if i==total else STAGES)+['P'+str(k) for k in range(4)]
@lru_cache(None)
def examples(p,split):
    if p.startswith('P'):
        assert split=='dev'
        data=get(p)
        return train_rows([data[j] for j in probeidx(data)],'H')
    return list(view(get(split),p))
def raw(n,i,p,split):
    return CACHE/n/split/str(i)/(p+'.npz')
def marker(n,i,p,split):
    return OUT/n/split/str(i)/(p+'.json')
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
    rec=dict(questions=correct.size,em=correct.sum(),docs=doc.size,both=doc.sum(),
        groups=allok.size,all=allok.sum(),rank=rank.sum(),lost=lost.sum(),
        changed=changed.sum() if k==2 else '',changed_n=doc.size if k==2 else '',
        rank_ties=(margin==0).sum(),Gpositive=(margin.mean(-1)>0).sum())
    for label in ['special','person','yesterday','endpoint','punctuation','other']:
        rec[label]=(error==label).sum()
        rec['lost_'+label]=((error==label)&lost[...,None]).sum()
    assert sum(rec[k] for k in ('person','special','yesterday','endpoint','punctuation','other'))==rec['questions']-rec['em']
    return rec,dict(correct=correct,rank=rank,doc=doc,group=allok,error=error,margin=margin,answer=answer)
def evaluate(n,i,split):
    if split=='confirm':
        from freeze5 import verify
        verify(n)
    start=time.time()
    w=load(n,i);c=codec()
    fit={}
    for p in eval_panels(n,i,split):
        path=raw(n,i,p,split);mark=marker(n,i,p,split)
        k=size(p)
        rows=examples(p,split)
        if mark.exists():
            m=readj(mark)
            assert digest(path)==m['sha'] and fingerprint(w)==m['model']
            count=m['hits']
        else:
            clock=time.perf_counter()
            logits=[]
            for j in range(0,len(rows),48):
                block=rows[j:j+48]
                z=shared(w,c,[x[:2] for x in block],k)
                if j==0:assert np.array_equal(z,scores(w,'read','mean',c,block))
                assert z.dtype==np.float32 and np.isfinite(z).all()
                logits.append(z)
            z=np.concatenate(logits)
            pred=free(z)
            rec,arr=summary(rows,z,pred,k)
            count=int(rec['em'])
            # Save endpoints as FP32, and compact predictions separately for interruption recovery.
            buff=BytesIO()
            np.savez_compressed(buff,z=z,pred=pred)
            atomic(path,buff.getvalue())
            buf=BytesIO()
            np.savez_compressed(buf,pred=pred,margin=arr['margin'])
            atomic(mark.with_suffix('.npz'),buf.getvalue())
            write(mark,dict(sha=digest(path),model=fingerprint(w),hits=count,questions=len(rows),
                  seconds=time.perf_counter()-clock,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  small=digest(mark.with_suffix('.npz'))))
            print(n,split,i,p,'recorded',flush=True)
        if p.startswith('P'):fit[p]=count
    if split=='dev':
        path=OUT/n/'fit.json'
        info0=readj(path) if path.exists() else {}
        info0[str(i)]=fit
        write(path,info0)
    print(n,split,i,'finished',round(time.time()-start,3),flush=True)
def retrieve(n,i,p,split):
    path=raw(n,i,p,split)
    m=readj(marker(n,i,p,split))
    assert m['sha']==digest(path)
    with np.load(path,allow_pickle=False) as a:z,pred=a['z'],a['pred']
    assert np.array_equal(free(z),pred)
    rows=examples(p,split)
    rec,arr=summary(rows,z,pred,size(p))
    assert int(rec['em'])==m['hits']
    return rows,z,pred,rec,arr,m
def checks():
    c=codec()
    for p in PAN:
        rows=examples(p,'dev')[:8*size(p)]
        k=size(p)
        for mode in ['gold','first','last','wrong']:
            z=np.full((len(rows),2,len(rows[0][0])+2),-20.,dtype='f')
            for u,(t,q,y,i,m,s,j,ns,places) in enumerate(rows):
                index={'gold':j,'first':0,'last':k-1,'wrong':(j+1)%k}[mode]
                l,r=address(t,places[index]);z[u,0,l]=z[u,1,r]=10.
            pred=free(z)
            r,a=summary(rows,z,pred,k)
            assert r['em']=={'gold':len(rows),'first':8,'last':8,'wrong':0}[mode]
            assert r['all']==(4 if mode=='gold' else 0)
            if mode=='wrong':assert r['person']==len(rows)
        if k==2:
            assert not np.any(a['rank'])
        z[:]=-5.;z[:,0,2]=1;z[:,1,2]=2
        assert (free(z)==2).all()
    print('passed',PAN)
def worker(n,i,split):
    log=OUT/(n+'-'+split+'.txt')
    with log.open('a') as f:
        subprocess.run([sys.executable,'-u',__file__,'one',n,str(i),split],check=True,stdout=f,stderr=subprocess.STDOUT)
    print('scored',n,i,split,flush=True)
def schedule_eval(split,jobs,workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks=[pool.submit(worker,n,i,split) for n,i in jobs]
        for task in as_completed(tasks):task.result()
if __name__=='__main__':
    x=sys.argv[1]
    if x=='check':checks()
    elif x=='one':evaluate(sys.argv[2],int(sys.argv[3]),sys.argv[4])
    elif x=='dev':
        for i in [128,256,384,512]:
            jobs=[(n,i) for n in NAMES if info(n)[3]>=i and not (OUT/n/'fit.json').exists() or
                  info(n)[3]>=i and str(i) not in readj(OUT/n/'fit.json')]
            schedule_eval('dev',jobs,int(sys.argv[2]))
