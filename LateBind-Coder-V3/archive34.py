"""Archive the review separately from model parameters. Never include source datasets or SSH material."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

V=Path(__file__).resolve().parent
ROOT=V.parent
D=ROOT/'runs/v34-100m'
OUT=V/'results-v34'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def package():
    v2=ROOT/'LateBind-Coder-V2'
    files=[D/'data/manifest.json',D/'data/vocab.json',D/'long/summary.json',D/'long/settings.json']
    files.extend(D/'long'/name for name in ('late.pt','transformer.pt'))
    files.extend(v2/(name+'.py') for name in ('train','model','dataset','harness','infer'))
    files.extend(V/(name+'.py') for name in ('generate34','evaluate34','binding32','audit','pair','plan34','labels34'))
    target=D/'LateBind-Coder-V34-inference.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as zf:
        for f in files:
            zf.write(f,f.relative_to(ROOT))
        zf.writestr('README.txt',"""LateBind-Coder V3.4   /   CPU or CUDA on Linux with PyTorch
Run from the extracted directory. The command only prints the two predictions.
python3 LateBind-Coder-V3/generate34.py "Please produce a list in input order. Look through values for numbers no smaller than 23 and not multiples of 2. For each match, add 10 to each." --sig "def solve(values):" --symbolic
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
                 'native-lr.log','long/settings.json','long/summary.json']:
        shutil.copyfile(D/name,OUT/('native-lr.txt' if name=='native-lr.log' else Path(name).name))
    with (OUT/'external-ids.jsonl').open('w') as out:
        for src in ['opc34','external34','ace34']:
            for line in (D/(src+'.jsonl')).open():
                r=json.loads(line)
                print(json.dumps({k:r.get(k,r['id']) for k in ('group','id','origin')}),file=out)
    accepted={json.loads(line)['id'] for line in (D/'ace34.jsonl').open()}
    with (OUT/'ace-provenance.jsonl').open('w') as g:
        for line in (ROOT/'runs/v34-ace/provenance.jsonl').open():
            if json.loads(line)['id'] in accepted:
                g.write(line)
    with (OUT/'SHA256SUMS').open('w') as out:
        for p in sorted(OUT.iterdir()):
            if p.is_file() and p.name!='SHA256SUMS':
                print(sha(p),p.name,sep='  ',file=out)
    paths=[]
    for pattern in ['*.status','*-verified.json','*-gpu.csv','*.log','long/*.json*','seed-*/*.json*',
                    'long-*.jsonl','prior-*.jsonl','cpuon-*.jsonl','off-*.jsonl','rotate-*.jsonl','seed-*.jsonl',
                    'snapshot-*.jsonl','scores/*.json*','speed32/*.json','data/manifest.json',
                    'overlap.json','telemetry.json','metrics.json']:
        paths.extend(D.glob(pattern))
    with zipfile.ZipFile(D/'V34-experiment-records.zip','w',compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(set(paths)):
            zf.write(p,p.relative_to(D))
        for filename in ['protocol34.json','h3.sha256']:
            zf.write(V/filename,filename)
    print('records',len(set(paths)),sha(D/'V34-experiment-records.zip'))


if __name__=='__main__':
    import sys
    {'package':package,'release':release}[sys.argv[1]]()
