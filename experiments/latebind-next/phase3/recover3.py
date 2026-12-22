"""Replay the back half from a verified compact Adam checkpoint in a fresh directory."""
from fit3 import *
import tempfile,subprocess
def verify():
    n=MAIN[1]
    p=OUT/n
    m=p/'mid.npz'
    gold=json.loads((p/'done.json').read_text())
    with np.load(m,allow_pickle=False) as z:
        assert gold['meta']==json.loads(str(z['meta']))
        steps=len(json.loads(str(z['history'])))
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        root=Path(td)
        (root/n).mkdir()
        os.link(m,root/n/'resume.npz')
        shutil.copyfile(OUT/'train.jsonl',root/'train.jsonl')
        subprocess.run([sys.executable,str(DIR/'fit3.py'),n,'--every','0'],check=True,
            env=dict(os.environ,LB3_RUN=str(root)))
        end=json.loads((root/n/'done.json').read_text())
        assert end['full']==gold['full']
        ref=json.loads((p/'curve.json').read_text())
        got=json.loads((root/n/'curve.json').read_text())
        assert len(ref)==len(got)==128
        for a,b in zip(ref,got):
            for k in ['step','loss','gn','lr','positions','labels']:assert a[k]==b[k]
        write(REP/'resume.json',dict(name=n,step=steps,checkpoint=digest(m),tensor_fingerprint=end['full'],
            completed_steps=128,matching_objective_trace=True,identical_file=gold['sha256']==end['sha256']))
if __name__=='__main__':verify()
