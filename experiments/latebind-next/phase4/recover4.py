"""Restore a saved run in an empty directory and compare the rest of its trajectory."""
import tempfile,subprocess
from private4 import *
def check_private(folder):
    model=mid.split('/')[0]
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        d=Path(tmp)
        paths=[folder/('LB4-'+label+'.zip') for label in [model,'Adam0','Adam1','Adam2']]
        for p in paths:install(p,d)
        gold=json.loads((d/model/'done.json').read_text())
        ref=json.loads((d/model/'curve.json').read_text())
        assert fingerprint(restore(model,d/model/'model.npz'))==gold['full']
        assert digest(d/'vocab.json')==json.loads((REP/'data.json').read_text())['vocab']
        env=dict(os.environ,LATEBIND_RUN=tmp,LB4_RUN=tmp)
        dump(d/'train.jsonl',build('train'))
        with np.load(d/mid,allow_pickle=False) as z:assert len(json.loads(str(z['history'])))==64
        os.rename(d/mid,d/model/'resume.npz')
        for file in ['done.json','curve.json','model.npz','probe.json']:(d/model/file).unlink()
        subprocess.run([sys.executable,str(DIR/'train4.py'),'single',model],env=env,check=True)
        got=json.loads((d/model/'done.json').read_text())
        for k in ('full','fit','labels','inputs'):assert got[k]==gold[k]
        for i,r in enumerate(json.loads((d/model/'curve.json').read_text())):
            for k in ('loss','gn','lr','step','positions','labels'):assert r[k]==ref[i][k]
        write(REP/'recovery.json',dict(model=model,from_step=64,to_step=128,trace_identical=True,full=got['full'],archive_bytes_match=got['sha']==gold['sha']))
if __name__=='__main__':check_private(Path(sys.argv[1]))
