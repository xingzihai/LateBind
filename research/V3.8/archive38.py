"""Select only synthetic/public evidence, keeping weights and corpus private."""
import hashlib,sys,json,shutil
from pathlib import Path as P
from analyze38 import *

def save(dest,records):dest.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records))
def collect(root,dest):
    dest.mkdir(exist_ok=True)
    meta={}
    for group in ['micro','pilot1','pilot2']:
        base=root/group
        target=dest/group
        for file in base.glob('*/*'):
            if file.name=='summary.json' or file.match('steps*.jsonl') or file.parent.name=='scored' and file.suffix=='.jsonl':
                p=target/file.relative_to(base)
                p.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(file,p)
            if file.suffix=='.pt':
                meta[str(file.relative_to(root))]=dict(bytes=file.stat().st_size,sha256=hashlib.file_digest(file.open('rb'),'sha256').hexdigest())
    (dest/'private_hashes.json').write_text(json.dumps(meta,indent=2)+'\n')
    for name in ['probe-micro-CR','probe-micro-C0','probe-micro-C2','probe-micro-CJ','probe-dev-C0','probe-dev-C2','probe-dev-CJ','probe-pilot','dev-T','dev-L','dev-G']:
        base=root/name
        if not base.is_dir():continue
        folder=dest/name
        (folder/'scored').mkdir(exist_ok=True,parents=True)
        for f in base.glob('scored/*.jsonl'):
            save(folder/'scored'/f.name,rows(f))
        for f in base.glob('*-forced.jsonl'):
            save(folder/f.name,rows(f))
    for f in (root/'bench').glob('bench-*.json'):
        obj=read(f)
        for rec in obj['mixed'].values():rec.pop('answers')
        (dest/f.name).write_text(json.dumps(obj,separators=(',',':'))+'\n')
    shutil.copyfile(root/'bench/traffic.csv',dest/'traffic.csv')

def recalc(dest,out):
    for group in ['micro','pilot2']:pilots(dest/group,out/(group+'.csv'))
    data=[];signals=[];dev=[];timings=[]
    for folder in sorted(dest.iterdir()):
        if folder.name.startswith('probe-'):
            p,s=probes(folder)
            data+=p
            signals+=s
        f=folder/'scored/dev-normal.jsonl'
        if f.is_file():
            dev.append(dict(run=folder.name,**counts(rows(f))))
        if folder.match('bench-*.json'):
            obj=read(folder)
            for batch,result in obj['fixed'].items():
                timings.append(dict(arm=obj['arm'],batch=batch,tps=result['tps'],prefill_ms=result['prefill_ms'],
                     state_bytes=result['raw'][0]['state_bytes'],**dict(zip(['p50','p95','p99','max'],result['step_quantiles']))))
    table(out/'intervention.csv',data)
    table(out/'signals.csv',signals)
    table(out/'development.csv',dev)
    table(out/'cpu_speed.csv',timings)
if __name__=='__main__':
    if sys.argv[1]=='collect':collect(P(sys.argv[2]),P(sys.argv[3]))
    else:recalc(P(sys.argv[2]),P(sys.argv[3]))
