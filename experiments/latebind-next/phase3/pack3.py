"""Private transport bundles. Append only to a new archive. Verify before releasing scratch copies."""
from fit3 import *
from score3 import load_weight,unpack
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
from common import RUN,atomic

def sha(s):return hashlib.sha256(s).hexdigest()

def add_models(dest,names):
    links=OUT/'packages.json'
    mapping=json.loads(links.read_text()) if links.exists() else {}
    assert not set(mapping).intersection(names)
    meta={}
    with ZipFile(dest,'x',allowZip64=True) as z:
        z.write(RUN/'vocab.json','vocab.json',compress_type=ZIP_DEFLATED)
        for name in names:
            path=OUT/name
            record=json.loads((path/'done.json').read_text())
            assert digest(path/'model.npz')==record['sha256']
            for fn in ('model.npz','curve.json','done.json','probe.json'):
                rel=name+'/'+fn
                z.write(path/fn,rel,compress_type=ZIP_STORED if fn.endswith('npz') else ZIP_DEFLATED)
                meta[rel]=digest(path/fn)
        if set(CARM).issubset(names):
            mid=MAIN[1]+'/mid.npz'
            z.write(OUT/mid,mid,compress_type=ZIP_DEFLATED)
            meta[mid]=digest(OUT/mid)
        meta['vocab.json']=digest(RUN/'vocab.json')
        z.writestr('manifest.json',json.dumps(dict(models=names,sha256=meta),sort_keys=True,indent=2))
    with ZipFile(dest) as z:
        for f,h in meta.items():assert sha(z.read(f))==h
    for name in names:mapping[name]=os.path.relpath(dest.resolve(),OUT)
    write(links,mapping)
    print(dest.name,dest.stat().st_size,digest(dest),flush=True)

def release(names):
    # Only this run's duplicate ephemeral files. Also verifies the original full FP32 fingerprint.
    links=json.loads((OUT/'packages.json').read_text())
    for name in names:
        with ZipFile(OUT/links[name]) as z:
            path=OUT/name/'model.npz'
            if not path.is_file():continue
            data=z.read(name+'/model.npz')
            assert sha(data)==digest(path)
            restore(name,__import__('io').BytesIO(data))
            assert path.resolve().parent.parent==OUT
            path.unlink()

def install(src,dest):
    dest.mkdir(exist_ok=True,parents=True)
    with ZipFile(src) as z:
        manifest=json.loads(z.read('manifest.json'))
        for name,h in manifest['sha256'].items():
            path=(dest/name).resolve()
            if not path.is_relative_to(dest.resolve()):raise ValueError(name)
            raw=z.read(name)
            assert sha(raw)==h
            if path.exists():
                assert digest(path)==h
            else: atomic(path,raw)
        for name in manifest.get('models',[]):restore(name,dest/name/'model.npz')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['pack','install','clear-duplicates'])
    p.add_argument('file',type=Path)
    p.add_argument('names',nargs='*')
    args=p.parse_args()
    if args.kind=='pack': add_models(args.file,args.names)
    elif args.kind=='install': install(args.file,OUT)
    else: release(args.names)
