"""Export the project's own training augmentations, omitting external rows."""
import sys,json,hashlib,collections
from pathlib import Path
D=Path('research/V3.4')
V=Path('LateBind-Coder-V3')
out=D/'raw/augmentations'
out.mkdir(exist_ok=True)
sys.path.insert(0,str(V))
from prepare33 import generated
from phrases34 import make
from binding32 import codec
c=codec(Path('runs/v34-100m/data'))
def check(path,pool,items,n):
    source=(s[:3] for s in map(json.loads,path.open()) if s[0]==pool)
    with (out/(pool+'.jsonl')).open('w') as stream:
        for ix,(record,actual) in enumerate(zip(items,source,strict=True)):
            ids,p=c.pair(record)
            assert [pool,p,ids]==actual
            print(json.dumps(record,separators=(',',':')),file=stream)
    assert ix+1==n
check(Path('runs/v33-100m/data/additions.jsonl'),'wording',(v for v in generated() if v.get('split')=='train'),33344)
check(Path('runs/v34-100m/data/more.jsonl'),'phrases',make(True),50016)
with (out/'r1.jsonl').open('w') as stream:
    count=0
    for r in map(json.loads,open('runs/r1-v1/candidate/train.jsonl')):
        if r['group']=='r1-filter':
            print(json.dumps(r,separators=(',',':')),file=stream)
            count+=1
    assert count==16672
for f in ('runs/v100-r0/stability/delta.log','runs/v100-r0/stability/verified.log','runs/formal-s2702-5m/probes.jsonl',
          'runs/v100-r0/stability/backup/steps.jsonl','runs/v100-pilot/partial/steps-*.jsonl'):
    for p in Path().glob(f):
        dest=D/'raw'/p.relative_to('runs')
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(p.read_bytes())
source=[]
for glob in ('v32-100m/educational.parquet','v33-100m/spp.jsonl','v33-100m/tiny.jsonl','v33-100m/bigcode.parquet','v34-ace/*.parquet'):
    for p in Path('runs').glob(glob):
        with p.open('rb') as f:
            source.append(dict(file=p.name,bytes=p.stat().st_size,sha256=hashlib.file_digest(f,'sha256').hexdigest()))
(D/'configs/external_sources.json').write_text(json.dumps(source,indent=2)+'\n')
print(len(source),'external hashes')
