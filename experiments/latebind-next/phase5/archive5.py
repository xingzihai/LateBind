"""Private archives. All models have their own tokenizer and restart state."""
from train5 import *
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
from tempfile import TemporaryDirectory
from io import BytesIO
BASE=OUT/'private'
def package(label,files):
    path=BASE/('LB5-'+label+'.zip')
    BASE.mkdir(exist_ok=True)
    manifest={k:digest(p) for k,p in files.items()}
    if not path.exists():
        tmp=path.with_suffix('.partial')
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=1) as z:
            for k,p in files.items():
                z.write(p,k,compress_type=ZIP_STORED if '/raw/' in k else ZIP_DEFLATED)
            z.writestr('manifest.json',json.dumps(manifest,sort_keys=True))
        os.replace(tmp,path)
    with ZipFile(path) as z:
        assert set(z.namelist())==set(manifest)|{'manifest.json'}
        assert json.loads(z.read('manifest.json'))==manifest
        for k,h in manifest.items():assert hashlib.sha256(z.read(k)).hexdigest()==h
    entry=dict(archive=path.name,sha=digest(path),size=path.stat().st_size,members=manifest)
    p=BASE/(label+'.json')
    if p.exists():assert readj(p)==entry
    else:write(p,entry)
    print(path.name,entry['size'],len(manifest),flush=True)
    return path

def install(path,run=OUT,cache=CACHE):
    with ZipFile(path) as z:
        manifest=json.loads(z.read('manifest.json'))
        assert set(z.namelist())==set(manifest)|{'manifest.json'}
        for key,h in manifest.items():
            folder,sub=key.split('/',1)
            dest={'run':run,'cache':cache}[folder]
            p=(dest/sub).resolve()
            assert p.is_relative_to(dest.resolve())
            if not p.exists():
                b=z.read(key)
                assert hashlib.sha256(b).hexdigest()==h
                atomic(p,b)
            assert digest(p)==h
    return manifest

def endpoint(n,run=OUT,cache=CACHE):
    a,s,o,total=info(n)
    m=readj(run/n/'done.json')
    ck=cache/n/'resume.npz'
    assert digest(ck)==m['ckpt']
    S=state(s)
    meta=dict(model=n,total=total,initial=ids(S),setup=digest(REP/'setup.json'))
    hist=resume(ck,meta,S)
    assert all(m[k]==v for k,v in ids(S).items())
    assert hist==readj(run/n/'curve.json') and len(hist)==total
    ix=np.array(readj(REP/'test.json')['ix'])
    path=run/n/'model.npz'
    if not path.exists():save(path,dict(ix=ix,**compact(S[0],ix)))
    assert digest(path)==m['weight']
    return m['w']

def pack(label):
    vocab={'run/vocab.json':OUT/'vocab.json'}
    if label=='Data':
        files={**vocab,**{'run/'+k+'.jsonl':OUT/(k+'.jsonl') for k in ['P0','P1','P2','P3','dev','confirm']}}
        files['run/plans.json']=OUT/'plans.json'
        write(OUT/'plans.json',{f'{o}-{k}':plan(o,k) for o in [331,907] for k in range(4)})
        path=package(label,files)
    elif label=='Restart':
        n=name('B',11,331)
        path=package(label,dict(vocab,**{'cache/'+n+'/mid.npz':CACHE/n/'mid.npz'}))
    elif label in NAMES:
        n=label
        files={**vocab,'cache/'+n+'/resume.npz':CACHE/n/'resume.npz'}
        for k in ['curve.json','done.json']:files['run/'+n+'/'+k]=OUT/n/k
        path=package(label,files)
    elif label.startswith('Stages-'):
        n=label[7:]
        assert info(n)[3]==512
        files={'cache/'+n+f'/w{i}.npz':CACHE/n/f'w{i}.npz' for i in (128,256,384)}
        path=package(label,files)
    elif label.startswith('Eval-'):
        n=label[5:]
        files={}
        for split in ['dev','confirm']:
            for p in (OUT/n/split).glob('*/*'):files['run/'+p.relative_to(OUT).as_posix()]=p
            for p in (CACHE/n/split).glob('*/*.npz'):files['cache/'+p.relative_to(CACHE).as_posix()]=p
        for p in (OUT/n).glob('fit.json'):files['run/'+n+'/fit.json']=p
        assert len(files)==(3*(13+9)+1 if info(n)[3]==128 else 3*(13+9+18)+1)
        path=package(label,files)
    elif label=='Diagnostic':
        files={**vocab,'cache/diagnostic.npz':CACHE/'diagnostic.npz'}
        if (REP/'underfit.json').exists() and (n:=readj(REP/'underfit.json')['n']):
            for p in (OUT/(n+'-tiny')).glob('*'):files['run/'+p.relative_to(OUT).as_posix()]=p
            files['cache/'+n+'-tiny/resume.npz']=CACHE/(n+'-tiny')/'resume.npz'
        for p in OUT.glob('V5-*.log'):files['run/'+p.name]=p
        for p in OUT.glob('V5-*.txt'):files['run/'+p.name]=p
        path=package(label,files)
    else:raise ValueError(label)
    # Restore each private package to a new directory before it may leave the machine.
    with TemporaryDirectory(dir=CACHE) as tmp:
        work=Path(tmp)/'runs/phase5'; cache=Path(tmp)/'cache'
        f=install(path,work,cache)
        if label in NAMES:assert endpoint(n,work,cache)==readj(OUT/n/'done.json')['w']
        if label.startswith('Stages-'):
            for i in (128,256,384):
                rec=readj(OUT/n/'curve.json')[i-1]
                snap=cache/n/f'w{i}.npz'
                assert digest(snap)==rec['weights']
                w=state(info(n)[1])[0]
                with np.load(snap) as data:
                    for k in w:
                        if k=='E':w[k][data['ix']]=data[k]
                        else:w[k][...]=data[k]
                assert fingerprint(w)==rec['state']['w']
        if 'run/vocab.json' in f:assert digest(work/'vocab.json')==VOC
    write(BASE/(label+'.ok'),dict(sha=digest(path),installed=len(f)))
def imported(folder):
    for path in sorted(folder.glob('LB5-*.zip')):
        install(path)
    for n in NAMES:
        if (OUT/n/'done.json').exists():print(n,endpoint(n))
if __name__=='__main__':
    if sys.argv[1]=='install':imported(Path(sys.argv[2]))
    else:
        for label in sys.argv[1:]:pack(label)
