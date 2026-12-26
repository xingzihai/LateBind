"""Private only. All paths relative to isolated run/cache. No untrusted pickle."""
from train6 import *
from zipfile import ZipFile,ZIP_STORED
from io import BytesIO
from tempfile import TemporaryDirectory
from score6 import free
private=OUT/'private'
private.mkdir(exist_ok=True,parents=True)
def install(path,out,cache):
    with ZipFile(path,'r') as z:
        checks=json.loads(z.read('manifest.json'))
        assert len(z.namelist())==len(checks)+1
        for rel,h in checks.items():
            tag,k=rel.split('/',1)
            root={'data':out,'cache':cache}[tag]
            f=(root/k).resolve()
            assert root.resolve() in f.parents
            b=z.read(rel)
            assert hashlib.sha256(b).hexdigest()==h
            if f.exists():assert digest(f)==h,f
            else:atomic(f,b)
def loadmodel(n):
    s=factors(n.split('-')[0])[3]
    w=state(s)[0]
    path=CACHE/n/'model.npz'
    if not path.exists():
        return unpack(n,CACHE/n)
    with np.load(path,allow_pickle=False) as f:
        for k,v in w.items():
            if k=='E':v[f['ix']]=f[k]
            else:v[:]=f[k]
    assert fingerprint(w)==readj(OUT/n/'curve.json')[-1]['state']['w']
    return w
def unpack(n,d,export=True):
    s=factors(n.split('-')[0])[3]
    S=state(s)
    fn=d/'resume.npz'
    meta,h=restore(fn,S)
    assert meta['name']==n and len(h)==meta['end']
    with np.load(fn) as f:ix=f['ix']
    if export and len(h)==512:save(d/'model.npz',dict(ix=ix,**compact(S[0],ix)))
    return S[0]
def package(label):
    fn=private/('LB6-'+label+'.zip')
    tmp=fn.with_suffix('.part')
    if fn.exists() or fn.with_suffix('.zip.receipt').exists():return
    files=[OUT/'vocab.json']
    if label=='Data':
        files+=sorted(OUT.glob('p*.jsonl'))
        files=[x for x in files if x.name!='public_dev.jsonl']
        assert len(files)==21
    elif label.startswith('Confirm-'):
        for n in label.split('-')[1:]:
            raise ValueError('use Confirm_ prefix')
    elif label.startswith('Confirm_'):
        for n in label.split('_')[1:]:
            assert (OUT/n/'confirm512.json').exists()
            files+=[OUT/n/'confirm512.json',*sorted((CACHE/n/'confirm').glob('*.npz'))]
    else:
        n=label
        c=CACHE/n
        assert (OUT/n/'done.json').exists()
        files+=[OUT/(n+'.log'),OUT/n/'done.json',OUT/n/'curve.json',c/'resume.npz']
        files+=sorted(c.glob('w*.npz'))+sorted((c/'dev').glob('*.npz'))
        files+=sorted((OUT/n).glob('geo*.json'))+sorted((OUT/n).glob('dev*.json'))
    checks={}
    with ZipFile(tmp,'w',compression=ZIP_STORED) as z:
        for f in files:
            rel='cache/'+str(f.relative_to(CACHE)) if f.is_relative_to(CACHE) else 'data/'+str(f.relative_to(OUT))
            assert rel not in checks
            checks[rel]=digest(f)
            z.write(f,rel)
        z.writestr('manifest.json',json.dumps(checks,sort_keys=True))
    with TemporaryDirectory(dir=private) as td:
        d=Path(td)
        install(tmp,d,d/'cache')
        assert digest(d/'vocab.json')==VOC
        if label!='Data' and not label.startswith('Confirm_'):
            cc=d/'cache'/label
            unpack(label,cc,False)
            hist=readj(d/label/'curve.json')
            for p in cc.glob('w*.npz'):
                i=int(p.stem[1:])
                w=state(factors(label.split('-')[0])[3])[0]
                with np.load(p) as f:
                    for k,v in w.items():
                        if k=='E':v[f['ix']]=f[k]
                        else:v[:]=f[k]
                assert fingerprint(w)==hist[i-1]['state']['w']
        for p in (d/'cache').glob('*/*/*.npz'):
            with np.load(p) as f:assert np.array_equal(free(f['z']),f['pred'])
    os.replace(tmp,fn)
    print('checked',label,fn.stat().st_size,flush=True)
def reclaim(n):
    # Use only for an already archived run. Keep the endpoint needed for confirmation.
    r=private/f'LB6-{n}.zip.receipt'
    if not r.exists():return
    assert readj(r)['size']>0
    c=CACHE/n
    if (OUT/n/'reclaimed').exists():return
    if (c/'resume.npz').exists():
        if n.endswith('-P'):pass
        else:
            if not n.endswith(('-testP','-tiny')):unpack(n,c)
            (c/'resume.npz').unlink()
    for f in [*c.glob('w*.npz'),*(c/'dev').glob('*.npz'),OUT/'rolling'/(n+'.npz')]:f.unlink(missing_ok=True)
    atomic(OUT/n/'reclaimed',b'ok')
def service():
    while not (OUT/'stop-spool').exists():
        for d in sorted(OUT.glob('G*/done.json')):
            n=d.parent.name
            if (d.parent/'installed').exists():continue
            reclaim(n)
            if not (OUT/n/'reclaimed').exists() and shutil.disk_usage(private).free>480*2**20 and len(list(private.glob('*.zip')))<3:package(n)
        time.sleep(8)
if __name__=='__main__':
    if sys.argv[1]=='install':
        for fn in sorted(Path(sys.argv[2]).glob('LB6-*.zip')):install(fn,OUT,CACHE)
    elif sys.argv[1]=='service':service()
    else:
        for n in sys.argv[1:]:package(n)
