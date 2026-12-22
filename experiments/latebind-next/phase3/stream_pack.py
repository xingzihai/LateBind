"""Collect completed checkpoints under severe disk pressure; one durable entry per model."""
from pack3 import *
import os
from io import BytesIO

def stream(dest,names):
    files={}
    # The part is a normal readable ZIP between iterations. Only scratch duplicates
    # generated in this experiment are reclaimed, after reopening the completed zip.
    part=dest.with_suffix('.part')
    if dest.exists():raise FileExistsError(dest)
    if not part.exists():
        with ZipFile(part,'x') as z:z.write(RUN/'vocab.json','vocab.json',compress_type=ZIP_DEFLATED)
    with ZipFile(part) as z:
        for k in z.namelist():
            if k=='manifest.json':raise ValueError('staging already finalized')
            files[k]=sha(z.read(k))
    for n in names:
        d=OUT/n
        key=n+'/model.npz'
        if key not in files:
            assert digest(d/'model.npz')==json.loads((d/'done.json').read_text())['sha256']
            with ZipFile(part,'a') as z:
                for fn in ('done.json','curve.json','probe.json','model.npz'):
                    rel=n+'/'+fn
                    if rel not in files:
                        z.write(d/fn,rel,compress_type=ZIP_STORED if fn.endswith('npz') else ZIP_DEFLATED)
                        files[rel]=digest(d/fn)
        with ZipFile(part) as z:
            raw=z.read(key)
            assert sha(raw)==files[key]==json.loads((d/'done.json').read_text())['sha256']
            restore(n,BytesIO(raw))
        with part.open('rb') as fp:os.fsync(fp.fileno())
        if (d/'model.npz').exists():
            assert OUT==d.resolve().parent and digest(d/'model.npz')==files[key]
            (d/'model.npz').unlink()
        print(n,flush=True)
    with ZipFile(part,'a') as z:
        z.writestr('manifest.json',json.dumps(dict(models=names,sha256=files),sort_keys=True,indent=2))
    with ZipFile(part) as z:
        for f,h in files.items():assert sha(z.read(f))==h
    os.rename(part,dest)
    path=OUT/'packages.json'
    links=json.loads(path.read_text()) if path.exists() else {}
    links.update({n:os.path.relpath(dest.resolve(),OUT) for n in names})
    write(path,links)
    print(dest.name,dest.stat().st_size,digest(dest))
if __name__=='__main__': stream(Path(sys.argv[1]),sys.argv[2:])
