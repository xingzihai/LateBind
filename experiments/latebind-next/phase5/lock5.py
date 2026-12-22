from data5 import *
import platform,sys,numpy as np
def setup():
    files=readj(REP/'inputs.json')
    for p in files:
        b=(ROOT/p).read_bytes()
        assert hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()==files[p]
    for p in ['train5.py','data5.py','lock5.py','PROTOCOL.md','reports/data.json','reports/test.json','reports/inputs.json']:
        files['phase5/'+p]=None
    assert digest(REP/'data.json') in (DIR/'PROTOCOL.md').read_text()
    cfg=dict(files={p:digest(ROOT/p) for p in files},python=platform.python_version(),numpy=np.__version__,platform=platform.machine(),
             head='67c484060cf6566320081fb0b869890ca9b43d86',matrix=NAMES)
    path=REP/'setup.json'
    if path.exists():assert readj(path)==cfg
    else:write(path,cfg)
    print('setup',digest(path))
if __name__=='__main__':setup()
