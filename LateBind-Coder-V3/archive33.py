"""Archive the review separately from model parameters. Never include source datasets or SSH material."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

V=Path(__file__).resolve().parent
ROOT=V.parent
D=ROOT/'runs/v33-100m'
OUT=V/'results-v33'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def package():
    v2=ROOT/'LateBind-Coder-V2'
    files=[D/'data/manifest.json',D/'data/vocab.json',D/'long/summary.json',D/'long/settings.json']
    files.extend(D/'long'/name for name in ('late.pt','transformer.pt'))
    files.extend(v2/(name+'.py') for name in ('train','model','dataset','harness','infer'))
    files.extend(V/(name+'.py') for name in ('generate33','evaluate33','binding32','audit','pair','plan33'))
    target=D/'LateBind-Coder-V33-inference.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as zf:
        for f in files:
            zf.write(f,f.relative_to(ROOT))
        zf.writestr('README.txt',"""LateBind-Coder V3.3   /   CPU or CUDA on Linux with PyTorch
Run from the extracted directory. The command only prints the two predictions.
python3 LateBind-Coder-V3/generate33.py "Use only entries of values that are at least 23 and not divisible by 2. Give a list of values plus 10." --sig "def solve(values):" --symbolic
This is an inference bundle. Training data, optimizer states and test fixtures are omitted.
""")
    with zipfile.ZipFile(target) as zf:
        assert zf.testzip() is None
    print(target.name,sha(target))


def release():
    OUT.mkdir(exist_ok=True)
    assert all((D/(name+'.status')).read_text().strip()=='0' for name in ('seeds','long','finish'))
    for name in ['review.html','metrics.json','data/manifest.json','telemetry.json','overlap.json',
                 'long-verified.json','seed-2702-verified.json','seed-2703-verified.json','seed-2704-verified.json',
                 'error-types.json','native-lr.log','long/settings.json','long/summary.json']:
        shutil.copyfile(D/name,OUT/('native-lr.txt' if name=='native-lr.log' else Path(name).name))
    with (OUT/'external-ids.jsonl').open('w') as out:
        for src in ['approved','tiny-verified']:
            for line in (D/'data'/(src+'.jsonl')).open():
                r=json.loads(line)
                print(json.dumps({k:r[k] for k in ('group','id','origin')}),file=out)
    with (OUT/'SHA256SUMS').open('w') as out:
        for p in sorted(OUT.iterdir()):
            if p.is_file() and p.name!='SHA256SUMS':
                print(sha(p),p.name,sep='  ',file=out)
    paths=[]
    for pattern in ['*.status','*-verified.json','*-gpu.csv','*.log','long/*.json*','seed-*/*.json*',
                    'long-*.jsonl','prior-*.jsonl','cpuon-*.jsonl','off-*.jsonl','seed-*.jsonl',
                    'snapshot-*.jsonl','scores/*.json*','speed32/*.json','data/manifest.json',
                    'overlap.json','telemetry.json','error-types.json','metrics.json']:
        paths.extend(D.glob(pattern))
    with zipfile.ZipFile(D/'V33-experiment-records.zip','w',compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(set(paths)):
            zf.write(p,p.relative_to(D))
        for filename in ['protocol33.json','stress33.sha256','h2.sha256']:
            zf.write(V/filename,filename)
    print('records',len(set(paths)),sha(D/'V33-experiment-records.zip'))


if __name__=='__main__':
    import sys
    {'package':package,'release':release}[sys.argv[1]]()
