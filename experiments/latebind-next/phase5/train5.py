"""Explicit long schedule; a fresh state per run. No evaluation-set selection."""
from data5 import *
from fit3 import fingerprint,pack,compact,checkpoint,resume
from address import model,objective,extract,adam,check,save,CFG
from score3 import scores,legal,hidden
from fork4 import shared
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,time,resource,numpy as np,shutil

def hashbatch(data):
    h=hashlib.sha256()
    for a in data:h.update(a.tobytes())
    return h.hexdigest()
def prepare_rows(k,tiny=False):
    c=codec()
    data=get(k)
    if tiny:data=[data[j] for j in probeidx(data,32)]
    rows=train_rows(data,'H')
    b,y=pack(c,rows)
    assert b[0].shape==(len(rows),50) and np.all(b[1]==41) and np.all(b[2]==49)
    for (t,q,a,i,m,s,j,ns,loc),pos in zip(rows,y):
        assert extract(t,*pos)==a==loc[j] and ns[j] in q and pos[1]==pos[0]+1
    return b,y,rows
def state(seed):
    w=model('read',seed=seed)
    assert sum(x.size for x in w.values())==7082240
    return [w]+[{k:np.zeros_like(v) for k,v in w.items()} for j in range(2)]
def ids(S):return dict(zip(('w','m','v'),map(fingerprint,S)))
def advance(S,b,y,i,total):
    tick=time.perf_counter()
    loss,g=objective(S[0],'read',b,y,offset='mean')
    lr=lr_at(i,total,.0008)
    gn=adam(*S,g,y.size,i,lr)
    assert np.isfinite(loss+gn)
    return dict(step=i,lr=lr,loss=float(loss/y.size),gn=gn,batch=hashbatch((*b,y)),positions=int(sum(b[2]+1)),labels=y.size,
        seconds=time.perf_counter()-tick,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def fixture():
    g=check('read','mean')
    S=state(71);w=S[0]
    c=codec()
    blocks=[prepare_rows('P'+str(i)) for i in range(4)]
    ix=np.unique(blocks[0][0][0])
    assert all(np.array_equal(ix,np.unique(b[0])) for b,y,r in blocks)
    assert all(np.array_equal(blocks[0][1],y) for b,y,r in blocks)
    for o in [331,907]:
        for k in range(1,4):
            for batch in plan(o,k):
                assert not np.any(np.all(blocks[0][0][0][batch]==blocks[k][0][0][batch],axis=1))
    rows=blocks[0][2][:64]
    pairs=[r[:2] for r in rows]
    z=shared(w,c,pairs,2)
    ref=scores(w,'read','mean',c,rows)
    assert np.array_equal(z,ref)
    short=[pairs[0],(pairs[1][0][:-7],pairs[1][1])]
    from address import inputs
    b=inputs(c,short)
    p=objective(w,'read',b,offset='mean')
    b[0][1,b[-1][1]+1:]=590
    assert objective(w,'read',b,offset='mean')==p
    keys,q,l,h=hidden(w,'read','mean',c,rows)
    assert np.array_equal(keys[:,40],(h[:,40]+h[:,41])*.5)
    assert np.array_equal(keys[::2],keys[1::2])
    a,e=legal(41)
    assert max(e)==40 and max(e-a)==9
    pred=objective(w,'read',inputs(c,pairs),offset='mean')
    assert all(pred[i]==(a[v],e[v]) for i,v in enumerate((z[:,0,a]+z[:,1,e]).argmax(1)))
    rec=advance(S,b=tuple(x[:64] for x in blocks[0][0]),y=blocks[0][1][:64],i=1,total=128)
    old=state(71)
    from fit3 import step
    r=step(*old,tuple(x[:64] for x in blocks[0][0]),blocks[0][1][:64],'read','mean',1)
    assert ids(old)==ids(S) and rec['loss']==r['loss']
    for o in [331,907]:
        for k in range(4):
            assert key(json.dumps(plan(o,k)))==readj(REP/'data.json')['plans'][f'{o}-{k}']
    write(REP/'test.json',dict(gradient=g,identity=ids(S),mean_q=True,suffix_padding=True,shared_equal=True,
        first=rec,ix=ix.tolist(),full_row_divergence=True))
    print('validated',rec,flush=True)
def run(n,stop=512,tiny=False):
    a,seed,o,total=info(n)
    if tiny:total=128
    label=n+('-tiny' if tiny else '')
    public=OUT/label
    d=CACHE/label
    for p in [d,public]:p.mkdir(exist_ok=True,parents=True)
    f=public/'done.json'
    if f.exists():
        assert (d/'resume.npz').exists()
        return
    t0=time.time()
    S=state(seed)
    w=S[0]
    ix=np.array(readj(REP/'test.json')['ix'])
    protocol=readj(REP/'setup.json')
    for path,h in protocol['files'].items():assert digest(ROOT/path)==h,path
    meta=dict(model=label,total=total,initial=ids(S),setup=digest(REP/'setup.json'))
    fn=d/'resume.npz'
    hist=resume(fn,meta,S) if fn.exists() else []
    if hist:
        assert ids(S)==hist[-1]['state']
        if len(hist)==128 and n==name('B',11,331) and not tiny and not (d/'mid.npz').exists():os.link(fn,d/'mid.npz')
    old=len(hist)
    for k in range(total//128):
        if (k+1)*128<=old:continue
        b,y,rows=prepare_rows('P'+str(k if a=='C' else 0),tiny)
        if not tiny:assert np.array_equal(ix,np.unique(b[0]))
        batches=plan(o,k)
        if tiny:
            small=list(range(256));random.Random(331).shuffle(small)
            batches=[small[j:j+64] for j in range(0,256,64)]*32
        for j,idx in enumerate(batches):
            i=k*128+j+1
            if i<=old:continue
            x=tuple(z[idx] for z in b)
            rec=advance(S,x,y[idx],i,total)
            hist.append(rec)
            if i%64==0 or i==129 or i==stop:
                rec['state']=ids(S)
            if i%128==0:
                snap=d/f'w{i}.npz'
                save(snap,dict(ix=ix,**compact(w,ix)))
                with np.load(snap,allow_pickle=False) as saved:
                    assert all(np.array_equal(saved[z],x) for z,x in compact(w,ix).items())
                rec['weights']=digest(snap)
            if i%64==0 or i==stop:
                checkpoint(fn,meta,hist,ix,S)
                if i==128 and n==name('B',11,331) and not tiny:
                    mid=d/'mid.npz'
                    if not mid.exists():os.link(fn,mid)
            if i%16==0 or i==stop or i==129:
                write(public/'curve.json',hist)
                print(label,i,round(rec['loss'],6),int(time.time()-t0),flush=True)
            if i==stop and i<total:return
    assert len(hist)==total
    # Recover all snapshot digests even on restart.
    for i in range(128,total+1,128):
        path=d/f'w{i}.npz'
        if i==total and not path.exists():save(path,dict(ix=ix,**compact(w,ix)))
        hist[i-1]['weights']=digest(path)
    write(public/'curve.json',hist)
    target=public/'model.npz'
    shutil.copyfile(d/f'w{total}.npz',target)
    assert digest(target)==hist[-1]['weights']
    write(f,dict(**meta,**ids(S),weight=digest(target),ckpt=digest(fn),steps=total,
           seconds=sum(z['seconds'] for z in hist),peak=max(z['peak_kib'] for z in hist),
           process_end=time.time(),last_start=t0,restored=old))
def load(n,i):
    a,s,o,total=info(n)
    d=OUT/n
    path=d/'model.npz' if i==total else CACHE/n/f'w{i}.npz'
    rec=readj(d/'curve.json')[i-1]
    assert digest(path)==rec['weights']
    w=model('read',seed=s)
    with np.load(path,allow_pickle=False) as f:
        for k in w:
            if k=='E':w[k][f['ix']]=f[k]
            else:w[k][...]=f[k]
    assert fingerprint(w)==rec['state']['w']
    return w
def schedule(n):
    with (OUT/(n+'.log')).open('a') as f:
        subprocess.run([sys.executable,'-u',__file__,'single',n],stdout=f,stderr=subprocess.STDOUT,check=True)
    print('done',n,flush=True)
def queue(workers):
    ns=[name(a,s,o) for s,o in CONFIG for a in 'BC']+NAMES[:6]
    if not (OUT/'start.json').exists():write(OUT/'start.json',dict(start=time.time(),workers=workers,names=ns))
    with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(schedule,ns))
    print('all training complete',flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='test':fixture()
    elif mode=='queue':queue(int(sys.argv[2]))
    elif mode=='tiny':run(sys.argv[2],tiny=True)
    elif mode=='single':run(sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 512)
