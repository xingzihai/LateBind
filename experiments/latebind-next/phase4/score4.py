"""Extract first, score candidate margins second. Non-neural baselines use separate code."""
from train4 import *
from panels4 import *
from score3 import legal,compact_save,unpack,scores,arrays
from common import atomic
import csv
def load(n):
    path=OUT/n
    done=json.loads((path/'done.json').read_text())
    assert digest(path/'model.npz')==done['sha']
    if n.endswith(('gate','query')):
        from head4 import rebuild
        w=rebuild(n,path/'model.npz')
    else:w=restore(n,path/'model.npz')
    assert fingerprint(w)==done['full']
    return w
def addr(t,y):
    i=t.index(y)+2
    return i,i+len(y)-1
def decode(r,z):
    t,q,y,i,m,s,j,n,loc=r
    a,b=legal(len(t)+2)
    left,right=z
    value=left[a]+right[b]
    k=value.argmax()
    chosen=(a[k],b[k])
    # Everything below this line uses references for diagnostics only.
    gold=addr(t,y)
    cand=[addr(t,x) for x in loc]
    def span(x):return left[x[0]]+right[x[1]]
    ok=extract(t,*chosen)==y
    err=0 if ok else 1 if a[k]<2 else 2 if chosen in cand else 3 if b[k]-a[k]+1!=len(y) else 4
    return (*chosen,ok,err,span(gold),max(span(x) for x in cand if x!=gold),value[k],max(value[:2]))
def grid_alias(p):
    if p.endswith('aligned') and len(p.split('-')[1])==2:return p.replace('aligned','plain')
    if p=='v-在-0-0-2-both':return 'v-在-0-0-2-plain'
    return p
def infer(w,n,c,rows):
    if n.endswith(('gate','query')):
        from head4 import score
        return score(w,n,c,rows)
    return scores(w,n.split('-')[0],'mean',c,rows)
def run_model(n,split):
    out=OUT/n/split
    out.mkdir(exist_ok=True,parents=True)
    if split=='confirm':
        frozen=json.loads((REP/'freeze.json').read_text())
        assert frozen['models'][n]==json.loads((OUT/n/'done.json').read_text())['full']
        assert all(digest(DIR/p)==h for p,h in frozen['files'].items())
    data=get(split)
    c=prepare('char')
    w=load(n)
    log=out/'index.json'
    idx=json.loads(log.read_text()) if log.exists() else {}
    for p in panels(n):
        start=time.monotonic()
        path=out/(p+'.npz')
        if p in idx:
            assert digest(path)==idx[p]['sha']
            continue
        src=grid_alias(p)
        if src!=p:
            assert list(view(data,p))==list(view(data,src))
            atomic(path,(out/(src+'.npz')).read_bytes())
        else:
            rows=list(view(data,p))
            pred=[]
            for i in range(0,len(rows),48):
                sub=rows[i:i+48]
                if n.startswith('read-') and not n.endswith(('gate','query')):
                    from fork4 import shared
                    z=shared(w,c,[r[:2] for r in sub],size(p))
                    if i==0: assert np.array_equal(z,infer(w,n,c,sub))
                else: z=infer(w,n,c,sub)
                pred.extend(decode(r,v) for r,v in zip(sub,z,strict=True))
            compact_save(path,np.asarray(pred,dtype='f'))
        idx[p]=dict(sha=digest(path),seconds=round(time.monotonic()-start,5),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,alias=src if src!=p else '')
        write(log,idx)
        if p in FULL:print(n,split,p,idx[p]['seconds'],flush=True)
    assert set(idx)==set(panels(n))
    print(n,split,'complete',flush=True)
def fetch(n,split,p):
    base=OUT/n/split
    path=base/(p+'.npz')
    assert digest(path)==json.loads((base/'index.json').read_text())[p]['sha']
    return unpack(path).reshape(-1,2,2,size(p),8)
def events(a):
    ok=a[...,2].astype(bool)
    d=a[...,4].astype('d')-a[...,5]
    e=dict(em=ok,doc=ok.all(-1),all=ok.all((2,3)),pos=d>0,tie=d==0,rank=(d>0).all(-1))
    if a.shape[-2]==2:
        v,g=arrays(a)
        e.update(four=v['four'],both=v['both'],dual=v['dual'],competition=v['competition'],changed=v['changed'],person=v['person'],Gpositive=g>0,Gtie=g==0)
        for label,num in zip(['special','other_city','length','offset'],[1,2,3,4]):
            kind=a[...,3]==num
            e[label]=kind
            e['dual_'+label]=kind & v['competition'][...,None]
            e['pos_'+label]=kind & (d>0)
    return e
def export(n,split,p,dest):
    a=fetch(n,split,p)
    with open(dest,'x',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('cluster mirror swap person text q gold output start end ok error gold_score foil best special d G'.split())
        for t,q,y,i,m,s,j,ns,loc in view(get(split),p):
            x=a[i,m,s,j]
            d=a[i,m,s,:,4].astype('d')-a[i,m,s,:,5]
            h,l,ok,err=map(int,x[:4])
            z=extract(t,h,l)
            assert int(z==y)==ok
            wr.writerow([i,m,s,j,t,q,y,z,h,l,ok,err,*map(float,x[4:]),d[j],d.mean() if len(d)==2 else ''])
def batch(split,ns,workers):
    def do(n):
        with (OUT/f'{n}-{split}.log').open('a') as f:
            subprocess.run([sys.executable,'-u',str(DIR/'score4.py'),'single',split,n],check=True,stdout=f,stderr=subprocess.STDOUT)
        print('done',n,flush=True)
    assert len(ns)==len(set(ns)) and 1<=workers<=8
    with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(do,ns))
if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='single':
        import fcntl
        with (OUT/a[2]/(a[1]+'.lock')).open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            run_model(a[2],a[1])
    elif a[0]=='export':export(*a[1:])
    else:batch(a[0],sum([dict(core=CORE,other=OTHER,cover=COVER).get(n,[n]) for n in a[2:]],[]),int(a[1]))
