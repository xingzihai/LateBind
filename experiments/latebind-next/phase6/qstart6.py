"""Run the pre-registered second path only after the complete five-arm grid."""
import train6
from dev6 import *
from query6 import derivative, second
QSHA='341d9e19c1558f26cde42f771f32b37cf79bc6a4d0a3d9b05c6929b00a0f655b'
BASE=sorted(unit(*x)+'-'+a for x in grid() for a in ['R0','R25','R50','R75','R100'])
EXTRA=[unit(*x)+'-'+a for x in grid()[:8] for a in ['Q1','Q2']]
def check():
    verify_lock()
    assert digest(DIR/'query6.py')==QSHA
    assert not (REP/'freeze.json').exists()
def validate_second():
    check()
    stat=[]
    for p in [1,2]:
        c=codec();b,_,r=validate(c,dataset(p,1,'P0'))
        q=second(b,'Q1');z=second(b,'Q2')
        assert np.array_equal(q,b[0][:,-9:]) and z.shape==q.shape==(8192,9)
        for i,(_,s,_,_,_,_,j,ns,_) in enumerate(r):
            style=int(s.startswith('今天'))
            assert s==ask(ns[j],style)
            assert np.array_equal(z[i,1:-1],c.encode(ask('某人',style)))
            assert np.array_equal(np.flatnonzero(z[i]!=q[i]),[1+2*style,2+2*style])
        stat.append(dict(pool=p,n=len(q),neutral=len(np.unique(z,axis=0)),length=q.shape[1]))
    out=dict(source=QSHA,finite_difference=derivative(),train=stat)
    print(out,flush=True)
    return out
def ensure():
    check()
    names=set(names_done())
    assert set(BASE)<=names<=set(BASE+EXTRA)
    ready(BASE)
    g=dev(BASE)
    trajectories()
    assert g['triggered']
    if g['underfit']:diagnostic(g)
    audit=validate_second()
    write(REP/'query-ready.json',dict(baselines=len(BASE),new=EXTRA,gate=g,check=audit))
def one(n):
    check()
    lock=readj(REP/'query-ready.json')
    assert lock['check']['source']==QSHA and lock['gate']['triggered'] and n in lock['new']==EXTRA
    assert set(BASE)<=set(names_done())
    # Write the extra first snapshot before committing the 128-step rolling state.
    original=train6.roll
    def keep(path,meta,hist,ix,S):
        if len(hist)==128:
            assert ids(S)==hist[-1]['state']
            save(path.parent/'w128.npz',dict(ix=ix,**compact(S[0],ix)))
        original(path,meta,hist,ix,S)
    train6.roll=keep
    train6.run(n)
def job(n):
    if (OUT/n/'done.json').exists():return
    with (OUT/(n+'.log')).open('a') as f:
        subprocess.run([sys.executable,'-u',__file__,'one',n],stdout=f,stderr=subprocess.STDOUT,check=True)
    print(n,'done',time.time(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='test':validate_second()
    elif sys.argv[1]=='one':one(sys.argv[2])
    else:
        ensure()
        with ThreadPoolExecutor(int(sys.argv[1])) as ex:list(ex.map(job,EXTRA))
