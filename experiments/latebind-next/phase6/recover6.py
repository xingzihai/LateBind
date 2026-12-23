"""Verify a batch of returned originals against local receipts. Stage only in incoming/."""
from archive6 import *
def recover(f):
    n=f.stem[4:]
    d=readj(private/(f.name+'.receipt'))
    assert digest(f)==d['hash']
    for a in d['attrs']:
        k=a['name']
        v=a['value'].encode()
        if k not in os.listxattr(f):os.setxattr(f,k,v,os.XATTR_CREATE)
        assert os.getxattr(f,k)==v
    with TemporaryDirectory(dir=OUT) as td:
        d=Path(td)
        install(f,d,d/'cache')
        assert digest(d/'vocab.json')==VOC
        assert readj(d/n/'curve.json')==readj(OUT/n/'curve.json')
        unpack(n,d/'cache'/n,False)
        t=CACHE/n
        t.mkdir(parents=True,exist_ok=True)
        if n.endswith('-P'):
            src=d/'cache'/n/'resume.npz'
            if (t/src.name).exists():assert digest(src)==digest(t/src.name)
            else:shutil.copyfile(src,t/src.name)
        else:
            unpack(n,d/'cache'/n,True)
            shutil.copyfile(d/'cache'/n/'model.npz',t/'model.npz')
        (OUT/'verified').mkdir(exist_ok=True)
        atomic(OUT/'verified'/n,b'1')
        print(n,'verified',flush=True)
    if '--clear-staging' in sys.argv:f.unlink()
if __name__=='__main__':
    for f in (OUT/'incoming').glob('LB6-G*.zip'):recover(f)
