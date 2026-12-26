"""Install one archive at a time, with a bounded local cache. Original ZIPs remain private."""
from archive6 import *
import re
def put(src,dst):
    if dst.exists():assert digest(src)==digest(dst),dst.name
    else:atomic(dst,src.read_bytes())
def ingest(src):
    m=re.fullmatch(r'LB6([BC]?)-(Data|G[12]C[12]P[12]I(?:61|73)O[12]-(?:P|testP|R0|R100|R25|R50|R75|Q1|Q2))\.zip',src.name)
    assert m,src.name
    edition,n=m.groups()
    if n!='Data' and n.startswith('G2') and n.endswith(('-P','-testP')):
        assert edition=='B','choose G2 prefixes from the complete B series'
    verify_lock()
    with TemporaryDirectory(dir=OUT) as td:
        tmp=Path(td)
        install(src,tmp,tmp/'cache')
        assert digest(tmp/'vocab.json')==VOC
        put(tmp/'vocab.json',OUT/'vocab.json')
        if n=='Data':
            hashes=readj(REP/'data.json')['sha']
            for split,h in hashes.items():
                f=tmp/(split+'.jsonl')
                assert digest(f)==h
                put(f,OUT/f.name)
        else:
            cp=tmp/'cache'/n
            unpack(n,cp,not n.endswith(('-P','-testP')))
            fn='resume.npz' if n.endswith(('-P','-testP')) else 'model.npz'
            put(cp/fn,CACHE/n/fn)
            log=tmp/(n+'.log')
            put(log,OUT/log.name)
            for f in (tmp/n).glob('*.json'):
                if f.name!='done.json':put(f,OUT/n/f.name)
            assert readj(tmp/n/'done.json')['name']==n
            atomic(OUT/n/'installed',b'compact')
            put(tmp/n/'done.json',OUT/n/'done.json')
    print('checked',n,flush=True)
if __name__=='__main__':
    assert len(sys.argv)>1
    for p in sys.argv[1:]:ingest(Path(p))
