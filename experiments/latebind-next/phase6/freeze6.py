"""One fixed cohort. Rerunning only completes missing panels."""
from dev6 import *
from archive6 import loadmodel
LOCK=REP/'freeze.json'
def code():
    verify_lock()
    return {p.name:digest(p) for p in sorted(DIR.glob('*.py'))}
def freeze():
    assert not LOCK.exists() and not list(OUT.glob('G*/confirm512.json'))
    ns=names_done()
    ready(ns)
    gate=dev(ns)
    trajectories()
    if gate['underfit']:assert (REP/'diagnosis.json').exists()
    if any('-Q' in n for n in ns):
        assert gate['triggered'] and sum('-Q' in n for n in ns)==16
    weights={n:fingerprint(loadmodel(n)) for n in ns}
    assert len(set(weights.values()))==len(ns)
    private=OUT/'frozen.json'
    write(private,weights)
    write(LOCK,dict(names=ns,code=code(),gate=gate,verified=len(weights),timestamp=time.time()))
def verify(n,w):
    lock=readj(LOCK)
    assert n in lock['names'] and code()==lock['code']
    assert fingerprint(w)==readj(OUT/'frozen.json')[n]==readj(OUT/n/'curve.json')[-1]['state']['w']
def run_confirm(n):
    p=OUT/n/'confirm512.json'
    if p.exists():
        assert (CACHE/n/'confirm'/'512-rect4.npz').exists()
        return
    w=loadmodel(n)
    evaluate(w,n,512,'confirm')
    print(n,time.time(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='one':run_confirm(sys.argv[2])
    elif sys.argv[1]=='confirm':
        ns=readj(LOCK)['names']
        def work(n):subprocess.run([sys.executable,__file__,'one',n],check=True)
        print('begin',time.time(),flush=True)
        with ThreadPoolExecutor(int(sys.argv[2])) as ex:list(ex.map(work,ns))
        print('end',time.time(),flush=True)
