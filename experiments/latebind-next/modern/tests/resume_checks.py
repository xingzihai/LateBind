"""Compare two updates without interruption to one + restore + one."""
import argparse, json, os, sys, subprocess, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT, RUN, write

def check(a,b):
    def state(p):
        return np.load(p/'read-3e-04/resume.npz',allow_pickle=False)
    with state(a) as x,state(b) as y:
        assert set(x)==set(y) and str(x['info'])==str(y['info'])
        names=sorted(set(x)-{'info','history'})
        assert len(names)==150
        for k in names:
            assert x[k].dtype==y[k].dtype and x[k].shape==y[k].shape
            assert x[k].tobytes()==y[k].tobytes(),k
        def history(z):
            rows=json.loads(str(z['history']))
            assert [r['step'] for r in rows]==[1,2]
            return [{k:v for k,v in r.items() if k not in ('train_seconds','peak_kib')} for r in rows]
        assert history(x)==history(y)
        return dict(mode='read',peak=.0003,steps=2,interrupted_at=1,identical_arrays=len(names),
                    identical_training_metrics=True)

def train(path,stop):
    path.mkdir(exist_ok=True)
    for name in ('packed.npy','validation.npy','vocab.json'):
        if not (path/name).exists(): (path/name).symlink_to(RUN/name)
    subprocess.run([sys.executable,str(ROOT/'modern/pilot.py'),'read','0.0003','--stop',str(stop)],
                   check=True,env={**os.environ,'LATEBIND_RUN':str(path)})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compare',type=Path,nargs=2,metavar=('FULL','RESUMED'))
    args=p.parse_args()
    if args.compare:
        result=check(*args.compare)
    else:
        with tempfile.TemporaryDirectory(dir=RUN) as d:
            a,b=Path(d)/'full',Path(d)/'resumed'
            train(a,2)
            train(b,1)
            train(b,2)
            result=check(a,b)
    write(RUN/'resume-check.json',result)
    print(result)
