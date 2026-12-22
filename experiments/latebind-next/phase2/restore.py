"""Re-create NumPy weights and histories from the verified step-512 archive in a new directory."""
from pathlib import Path
import argparse,zipfile,json,hashlib
import numpy as np
from train_mix import train
from common import write,digest
from shortcuts import OUT,REPORT

def restore(archive,dest,compare):
    dest.mkdir(exist_ok=False,parents=True)
    report={}
    with zipfile.ZipFile(archive) as z:
        m=json.loads(z.read('manifest.json'))
        assert m['kind']=='resume'
        for head in ['token','span','extract','generate']:
            name='mix-read-'+head+'-11'
            f=dest/(name+'.resume')
            data=z.read(f.name)
            if hashlib.sha256(data).hexdigest()!=m['sha256'][f.name]: raise ValueError(f.name)
            f.write_bytes(data)
            del data
            with np.load(f,allow_pickle=False) as a:
                hist=json.loads(str(a['hist']))
            assert len(hist)==512
            # A complete run skips the step loop, so restore its history explicitly.
            write(f.with_suffix('.history'),hist)
            train('read',head,11,dest=dest)
            w=f.with_suffix('.npz')
            actual=digest(w)
            entry=dict(steps=len(hist),restored=actual)
            if compare:
                with np.load(w,allow_pickle=False) as a,np.load(OUT/w.name,allow_pickle=False) as b:
                    assert a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a.files)
                    entry.update(arrays=len(a.files),match=True,expected=digest(OUT/w.name))
                assert json.loads((OUT/(name+'.history')).read_text())==hist
            report[name]=entry
            print(name,actual,flush=True)
    write(dest/'verification.json',report)
    if compare: write(REPORT/'resume-archive.json',report)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--compare',action='store_true')
    a=parser.parse_args()
    restore(a.archive,a.dest,a.compare)
