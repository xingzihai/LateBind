"""Phase IV paired training. Run from experiments/latebind-next with the documented PYTHONPATH."""
from fit3 import plan,pack,init,fingerprint,checkpoint,resume,step,probe,restore,compact
from data4 import *
import numpy as np,sys,time,resource,subprocess
from address import objective,extract,check
from score3 import hidden,legal
from concurrent.futures import ThreadPoolExecutor
SEED=[11,23,47]
def group(m,arms,orders=(331,)):
    return [f'{m}-mean-{a}-{s}-{o}' for o in orders for s in SEED for a in arms]
CORE=group('read','DH',(331,907))
OTHER=group('multi','DH')+group('attention','DH')
COVER=group('read','XY')
def setup(n):
    mode,off,a,s,o=n.split('-')[:5]
    rows=train_rows(get('train'),a)
    assert key(json.dumps(rows))==json.loads((REP/'data.json').read_text())['arms'][a]['rows']
    if n.endswith('tiny'):
        rows=rows[:256]
        batches=plan(331,256)*32
    else:batches=plan(int(o))
    c=prepare('char')
    b,y=pack(c,rows)
    w=init(n)
    assert sum(x.size for x in w.values())==7082240
    ix=np.unique(b[0])
    assert len(ix)<256
    files=[DIR/'train4.py',DIR/'data4.py',ROOT/'phase3/fit3.py',ROOT/'phase2/address.py',ROOT/'modern/net.py',ROOT/'modern/pilot.py',ROOT/'modern/pointer.py',ROOT/'next.json',REP/'data.json']
    meta=dict(name=n,initial=fingerprint(w),batch=key(json.dumps(batches)),input=key(json.dumps(rows)),files={p.name:digest(p) for p in files})
    return w,b,y,rows,c,batches,ix,meta
def moments(w):return [{k:np.zeros_like(v) for k,v in w.items()} for _ in range(2)]
def verify():
    assert sorted(plan(331))==sorted(plan(907)) and plan(331)!=plan(907)
    record=dict(gradient={m:check(m,'mean') for m in ['read','multi','attention']},seeds={})
    for s in SEED:
        n=f'read-mean-D-{s}-331'
        w,b,y,rows,c,batches,ix,meta=setup(n)
        h,b2,y2,rows2,_,ba,_,meta2=setup(n.replace('-D-','-H-'))
        assert meta['initial']==meta2['initial'] and ba==batches and np.array_equal(y,y2)
        assert all(np.array_equal(z,t) for z,t in zip(b[1:],b2[1:]))
        for rows0 in (rows,rows2):
            assert all(extract(t,*pos)==a for (t,q,a,*_),pos in zip(rows0,y))
        keys,query,l,states=hidden(w,'read','mean',c,rows[:8])
        for k,size in enumerate(l):
            assert np.array_equal(keys[k,size-1],.5*(states[k,size-1]+states[k,size]))
            assert max(legal(int(size))[1])==size-1
        m,v=moments(w)
        def take(w,m,v,i):
            ids=batches[i-1]
            return step(w,m,v,tuple(z[ids] for z in b),y[ids],'read','mean',i)
        rec=take(w,m,v,1)
        path=OUT/'check.npz'
        checkpoint(path,meta,[rec],ix,[w,m,v])
        m2,v2=moments(h)
        assert resume(path,meta,[h,m2,v2])==[rec]
        for left,right in zip((w,m,v),(h,m2,v2)):assert fingerprint(left)==fingerprint(right)
        t=take(w,m,v,2)
        u=take(h,m2,v2,2)
        assert fingerprint(w)==fingerprint(h) and t['loss']==u['loss']
        record['seeds'][s]=dict(batch1=rec,recovered=fingerprint(w),initial=meta['initial'])
        path.unlink()
        del w,h,m,v,m2,v2
        print('verified',s,rec,flush=True)
    write(REP/'check.json',record)
def train(n):
    start=time.monotonic()
    out=OUT/n
    out.mkdir(parents=True,exist_ok=True)
    mode=n.split('-')[0]
    w,b,y,rows,c,batches,ix,meta=setup(n)
    weight=out/'model.npz'
    done=out/'done.json'
    if done.exists():
        r=json.loads(done.read_text())
        assert meta==r['meta'] and digest(weight)==r['sha']
        return
    m,v=moments(w)
    mid=out/'resume.npz'
    hist=resume(mid,meta,[w,m,v]) if mid.exists() else []
    for i,ids in enumerate(batches,1):
        if i<=len(hist):continue
        hist.append(step(w,m,v,tuple(z[ids] for z in b),y[ids],mode,'mean',i))
        if i%16==0:
            print(n,i,round(hist[-1]['loss'],5),round(time.monotonic()-start,2),flush=True)
            write(out/'curve.json',hist)
            if i in (32,64,96):
                checkpoint(mid,meta,hist,ix,[w,m,v])
                if i==64 and n=='read-mean-H-11-331' and not (out/'mid.npz').exists():os.link(mid,out/'mid.npz')
    del m,v
    h=fingerprint(w)
    temp=out/'tmp.npz'
    np.savez_compressed(temp,ix=ix,full=h,**compact(w,ix))
    os.replace(temp,weight)
    assert fingerprint(restore(n,weight))==h
    hits=probe(w,mode,'mean',c,rows[:512])
    by=Counter()
    for row,hit in zip(rows,hits):
        k=relation(*row[7])
        by[k+'_n']+=1
        by[k+'_ok']+=int(hit)
    write(out/'probe.json',hits)
    record=dict(meta=meta,sha=digest(weight),full=h,params=7082240,fit=sum(hits),fit_n=len(hits),by=by,
       labels=sum(r['labels'] for r in hist),inputs=sum(r['positions'] for r in hist),
       seconds=sum(r['seconds'] for r in hist),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    assert record['inputs']==409600 and record['labels']==16384
    write(done,record)
    mid.unlink(missing_ok=True)
    print('complete',n,sum(hits),len(hits),flush=True)
def run(n):
    with (OUT/(n+'.log')).open('a') as log:
        subprocess.run([sys.executable,'-u',str(DIR/'train4.py'),'single',n],stdout=log,stderr=subprocess.STDOUT,check=True)
    print(n,'done',flush=True)
if __name__=='__main__':
    kind=sys.argv[1]
    if kind=='check':verify()
    elif kind=='single':train(sys.argv[2])
    else:
        ns=dict(pilot=CORE[:2],rest=CORE[2:],other=OTHER,cover=COVER).get(kind,sys.argv[3:])
        assert len(ns)==len(set(ns))
        with ThreadPoolExecutor(max_workers=int(sys.argv[2])) as pool:list(pool.map(run,ns))
