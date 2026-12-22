"""Post hoc descriptive decomposition of existing records. No model inference."""
import csv
import numpy as np
from freeze3 import MAIN, PLUS, CARM, JOINT, get, REP, OUT, arrays, unpack, digest, json

def decompose():
    with (REP/'paired-names.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('split model overlap metric n reference shared gained lost'.split())
        for split in ('dev','confirm'):
            data=get(split)
            same_first=np.array([r['people'][0][0]==r['shared'][0] for r in data])
            assert same_first.sum()==len(data)//2
            for d,first in zip(data,same_first):
                assert (d['people'][0][1]==d['shared'][1])!=first
            for name in MAIN+PLUS+CARM+JOINT:
                folder=OUT/name/split
                meta=json.loads((folder/'metrics.json').read_text())['panels']
                def read_events(panel):
                    path=folder/(panel+'.npz')
                    assert digest(path)==meta[panel]['sha256']
                    return arrays(unpack(path).reshape(len(data),2,2,2,8))[0]
                ref,alt=map(read_events,('same','shared'))
                for which,mask in [('first',same_first),('last',~same_first)]:
                    for key in ['four','dual','both','changed']:
                        a,b=ref[key][mask],alt[key][mask]
                        writer.writerow([split,name,which,key,a.size,a.sum(),b.sum(),(~a & b).sum(),(a & ~b).sum()])

if __name__=='__main__': decompose()
