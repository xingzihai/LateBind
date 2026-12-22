"""Private packaging. Staged one file at a time on small disks. No storage IDs."""
from train4 import *
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
from common import atomic
import hashlib
mid='read-mean-H-11-331/mid.npz'
def sha(b):return hashlib.sha256(b).hexdigest()
def bundle(label,files):
    path=OUT/('LB4-'+label+'.zip')
    if not path.exists():
        temp=path.with_suffix('.tmp')
        hashes={}
        with ZipFile(temp,'w') as z:
            for f,src in files.items():
                b=src if isinstance(src,bytes) else src.read_bytes()
                hashes[f]=sha(b)
                z.writestr(f,b,compress_type=ZIP_STORED if f.endswith('.npz') else ZIP_DEFLATED)
            z.writestr('manifest.json',json.dumps(hashes,sort_keys=True))
        os.replace(temp,path)
    with ZipFile(path) as z:
        data=json.loads(z.read('manifest.json'))
        assert set(data)==set(files)
        for k,h in data.items(): assert h==sha(z.read(k))
    print(path.name,path.stat().st_size,digest(path),flush=True)
def pack(n):
    if n=='Adam':
        blob=(OUT/mid).read_bytes()
        part=(len(blob)+2)//3
        for i in range(3):bundle('Adam'+str(i),{mid+'.'+str(i):blob[i*part:(i+1)*part]})
        return
    if n=='CoreDev':
        files={}
        for model in CORE:
            folder=OUT/model/'dev'
            idx=json.loads((folder/'index.json').read_text())
            for k in idx:assert digest(folder/(k+'.npz'))==idx[k]['sha']
            assert len(idx)==(91 if model.endswith('331') else 14)
            for p in folder.glob('*'):files[p.relative_to(OUT).as_posix()]=p
        bundle(n,files)
        return
    if n=='records':
        pack('CoreDev')
        names=list(json.loads((REP/'freeze.json').read_text())['models'])
        parts={f.name:f for f in OUT.glob('*.jsonl')}
        parts.update({p.relative_to(OUT).as_posix():p for p in (OUT/'rules').rglob('*') if p.is_file()})
        parts.update({p.name:p for p in OUT.glob('*.log') if '/' not in p.read_text() and 'Traceback' not in p.read_text()})
        for split in ('dev','confirm'):
            i=1
            for model in names:
                if split=='dev' and model in CORE:continue
                for p in sorted((OUT/model/split).glob('*')):
                    if sum(f.stat().st_size for f in parts.values())+p.stat().st_size>15500000:
                        bundle(split+str(i),parts)
                        parts={};i+=1
                    parts[p.relative_to(OUT).as_posix()]=p
            bundle(split+str(i),parts)
            parts={}
        return
    path=OUT/n
    assert digest(path/'model.npz')==json.loads((path/'done.json').read_text())['sha']
    files={n+'/'+f:path/f for f in ('model.npz','curve.json','done.json','probe.json')}
    files['vocab.json']=RUN/'vocab.json'
    bundle(n,files)
def install(path,dest):
    with ZipFile(path) as z:
        for k,h in json.loads(z.read('manifest.json')).items():
            out=(dest/k).resolve()
            assert out.is_relative_to(dest.resolve())
            b=z.read(k)
            assert sha(b)==h
            if out.exists():assert digest(out)==h
            else:atomic(out,b)
    parts=[dest/(mid+'.'+str(i)) for i in range(3)]
    if all(p.exists() for p in parts) and not (dest/mid).exists():
        atomic(dest/mid,b''.join(p.read_bytes() for p in parts))
if __name__=='__main__':
    if sys.argv[1]=='install':
        for p in sys.argv[2:]:install(Path(p),OUT)
    else:
        for n in sys.argv[2:]:pack(n)
