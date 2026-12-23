"""Prefix sharing with bitwise verification, atomic rolling restarts."""
from data6 import *
from score6 import evaluate
def verify_lock():
    lock=readj(REP/'lock.json')
    for f,h in lock.items():assert digest(DIR/f)==h,f
    assert all(os.getenv(k+'_NUM_THREADS')=='1' for k in ['OPENBLAS','MKL','OMP'])
def restore(p,S):
    with np.load(p,allow_pickle=False) as a:meta=json.loads(str(a['meta']))
    assert meta['lock']==digest(REP/'lock.json')
    hist=resume(p,meta,S)
    assert ids(S)==hist[-1]['state'] and len(hist)==hist[-1]['step']
    return meta,hist
def make_batch(u,k,rate,tiny=False):
    g,c,p,s,o=factors(u)
    D=dataset(p,c,'P0')
    if k:
        new=dataset(p,c,'P'+str(k))
        chosen=mix(D,c)[k,rate]
        D=[new[j] if j in chosen else d for j,d in enumerate(D)]
    data=readj(REP/'data.json')
    b,y,rows=validate(codec(),D)
    assert key(json.dumps(rows,ensure_ascii=False))==data['mix'][f'p{p}c{c}R{rate}K{k}']
    batches=plan(g,o,k)
    assert key(json.dumps(batches))==data['plans'][f'{g}{o}{k}']
    if tiny:
        a=[j*8+t for j in probeidx(D,32) for t in range(8)]
        random.Random(6300+g).shuffle(a)
        batches=[a[i:i+64] for i in range(0,256,64)]*32
    return b,y,batches
def roll(p,meta,hist,ix,S):
    checkpoint(p,meta,hist,ix,S)
    if CACHE!=OUT/'cache' and os.getenv('LB6_MIRROR'):
        d=OUT/'rolling'
        d.mkdir(exist_ok=True)
        tmp=d/(meta['name']+'.tmp')
        shutil.copyfile(p,tmp)
        assert digest(tmp)==digest(p)
        os.replace(tmp,tmp.with_suffix('.npz'))
def run(n):
    verify_lock()
    u,a=n.split('-')
    g,c,p,s,o=factors(u)
    path=CACHE/n
    d=OUT/n
    for f in (path,d):f.mkdir(exist_ok=True,parents=True)
    if (d/'done.json').exists():return
    prefix=a in ['P','testP']
    tiny=a=='tiny'
    end=128 if prefix or tiny else 512
    S=state(s)
    ix=np.unique(make_batch(u,0,0)[0][0])
    qmode=a.startswith('Q')
    if qmode:
        from query6 import step_query
        ix=np.union1d(ix,codec().encode('某人'))
    meta=dict(lock=digest(REP/'lock.json'),name=n,initial=ids(S),end=end)
    fn=path/'resume.npz'
    h=[]
    if fn.exists():
        m,h=restore(fn,S)
        assert m==meta
    elif a.startswith('R'):
        m,h=restore(CACHE/(u+'-P')/'resume.npz',S)
        assert len(h)==128 and m['name']==u+'-P'
    start=len(h)
    for k in range(end//128):
        i=(k+1)*128
        if a.startswith('R') and k==0:continue
        if len(h)<i:
            b,y,batches=make_batch(u,k,int(a[1:]) if a.startswith('R') else 0,tiny)
            assert set(np.unique(b[0]))<=set(ix)
            for j,idx in enumerate(batches,k*128+1):
                if j<=len(h):continue
                if qmode:r=step_query(S,*batch(b,y,idx),j,a)
                else:r=advance(S,*batch(b,y,idx),j,512 if not tiny else 128)
                h.append(r)
                if j%64==0 or j==129:r['state']=ids(S)
                if j%64==0:
                    if j in (256,384):save(path/f'w{j}.npz',dict(ix=ix,**compact(S[0],ix)))
                    roll(fn,meta,h,ix,S)
                if j%16==0 or j==129:
                    write(d/'curve.json',h)
                    print(n,j,round(r['loss'],5),round(r['seconds'],3),time.time(),flush=True)
        if not (d/f'dev{i}.json').exists() and a!='testP':
            assert len(h)==i
            evaluate(S[0],n,i,'dev')
    assert len(h)==end
    write(d/'curve.json',h)
    write(d/'done.json',dict(**meta,restored=start,finished=time.time(),seconds=sum(z['seconds'] for z in h),rss=max(z['peak_kib'] for z in h)))
def pipeline(u,arms):
    def execute(a):
        n=u+'-'+a
        if not (OUT/n/'done.json').exists():
            with (OUT/(n+'.log')).open('a') as f:
                subprocess.run([sys.executable,'-u',__file__,'one',n],stdout=f,stderr=subprocess.STDOUT,check=True)
    if arms[0].startswith('R'):
        execute('P')
        if u==unit(*grid()[0]):
            execute('testP')
            h,t=[readj(OUT/(u+'-'+a)/'curve.json') for a in ['P','testP']]
            assert len(h)==len(t)==128
            assert all(x[k]==y[k] for x,y in zip(h,t) for k in ['loss','gn','batch','lr'])
            assert h[-1]['state']==t[-1]['state']
            write(REP/'fork.json',dict(unit=u,steps=128,identical=True))
    for a in arms:execute(a)
    print('complete',u,arms,time.time(),flush=True)
def tier(g,c,arms,workers):
    units=[unit(*f) for f in grid() if f[:2]==(g,c)]
    print('begin',g,c,arms,time.time(),flush=True)
    with ThreadPoolExecutor(workers) as executor:
        list(executor.map(lambda u:pipeline(u,arms),units))
if __name__=='__main__':
    if sys.argv[1]=='one':run(sys.argv[2])
    else:tier(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3].split(','),int(sys.argv[4]))
