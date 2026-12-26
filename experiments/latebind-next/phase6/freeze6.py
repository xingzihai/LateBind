"""One fixed cohort. Rerunning only completes missing panels."""
from dev6 import *
from score6 import PAN,free
LOCK=REP/'freeze.json'
def code():
    verify_lock()
    for rel,h in readj(REP/'inputs.json').items():
        if rel.endswith('.py') or rel=='next.json':
            b=(ROOT/rel).read_bytes()
            assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==h,rel
    assert digest(OUT/'vocab.json')==VOC
    return {'reports/lock.json':digest(REP/'lock.json'),**{p.name:digest(p) for p in sorted(DIR.glob('*.py'))}}
def freeze():
    from archive6 import loadmodel
    assert not LOCK.exists() and not list(OUT.glob('G*/confirm512.json'))
    assert not list(CACHE.glob('G*/confirm/*.npz'))
    ns=names_done()
    ready(ns,full=True)
    revision=code()
    check_inputs(ns)
    gate=dev(ns)
    trajectories()
    if gate['underfit']:assert (REP/'diagnosis.json').exists()
    assert gate['triggered']
    weights={n:fingerprint(loadmodel(n)) for n in ns}
    assert len(set(weights.values()))==len(ns)
    assert weights=={n:readj(OUT/n/'curve.json')[-1]['state']['w'] for n in ns}
    assert ns==names_done() and revision==code()
    for key,h in readj(REP/'data.json')['sha'].items():assert digest(OUT/(key+'.jsonl'))==h,key
    private=OUT/'frozen.json'
    if private.exists():assert readj(private)==weights
    else:write(private,weights)
    write(LOCK,dict(names=ns,code=revision,gate=gate,verified=len(weights),timestamp=time.time()))
def frozen():
    lock=readj(LOCK)
    cohort(lock['names'],full=True)
    weights=readj(OUT/'frozen.json')
    assert sorted(weights)==lock['names'] and len(weights)==lock['verified'] and code()==lock['code']
    return weights
def verify(n,w):
    assert fingerprint(w)==frozen()[n]==readj(OUT/n/'curve.json')[-1]['state']['w']
def cached(n,fp):
    missing=[]
    for panel in PAN:
        path=CACHE/n/'confirm'/f'512-{panel}.npz'
        if not path.exists():
            missing.append(panel)
            continue
        with np.load(path,allow_pickle=False) as f:
            z=f['z']
            assert str(f['fingerprint'])==fp and z.dtype==np.float32 and np.isfinite(z).all(),path
            assert len(z)==1024*size(panel) and np.array_equal(free(z),f['pred']),path
    return missing
def run_confirm(n):
    from archive6 import loadmodel
    fp=frozen()[n]
    assert fp==readj(OUT/n/'curve.json')[-1]['state']['w']
    p=OUT/n/'confirm512.json'
    old=readj(p) if p.exists() else {}
    missing=cached(n,fp)
    if not missing and set(old)==set(PAN):return
    evaluate(loadmodel(n),n,512,'confirm') # score6 reuses intact arrays.
    fresh=readj(p)
    if old:write(p,old)
    for panel,r in old.items():
        assert all(k=='seconds' or fresh[panel][k]==v for k,v in r.items()),(n,panel)
        fresh[panel]=r
    if old:write(p,fresh)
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
