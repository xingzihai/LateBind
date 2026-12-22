"""Export readable prediction CSV from private arrays. Build the private results bundle."""
import csv,zipfile,sys,os,hashlib
from p3data import *
from score3 import unpack,extract,load_weight,shape
from fit3 import MAIN,SEED,CORE,REORDER,PLUS,CARM
from pack3 import sha

def export(model,split,panel,dest):
    a=unpack(OUT/model/split/(panel+'.npz'))
    rows=list(records(get(split),'novel' if panel=='mask' else panel))
    assert len(a)==len(rows)
    step=3 if panel=='third' else 2
    with open(dest,'x',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('cluster mirror swap person text question reference answer start end correct failure gold_score foil_score best_score sentinel_score d G'.split())
        for k,((t,q,y,i,m,s,j,n,loc),v) in enumerate(zip(rows,a,strict=True)):
            start,end,ok,fail=map(int,v[:4])
            ans=extract(t,start,end)
            assert ok==int(ans==y)
            pair=a[k-j:k-j+2]
            g=(sum(map(float,pair[:,4]))-sum(map(float,pair[:,5])))/2
            w.writerow([i,m,s,j,t,('某人'+q[2:] if panel=='mask' else q),y,ans,start,end,ok,fail,
                     *map(float,v[4:]),float(v[4])-float(v[5]),g if j<2 else ''])

def bundle(dest):
    names=json.loads((REP/'freeze.json').read_text())['models']
    manifest={}
    with zipfile.ZipFile(dest,'x') as z:
        def add(path):
            k=path.relative_to(OUT).as_posix()
            z.write(path,k,compress_type=zipfile.ZIP_STORED if k.endswith('.npz') else zipfile.ZIP_DEFLATED)
            manifest[k]=digest(path)
        for split in SEEDS:add(OUT/(split+'.jsonl'))
        for n in names+['rules']:
            for s in ['dev','confirm']:
                p=OUT/n/s
                add(p/'metrics.json')
                for a in sorted(p.glob('*.npz')):add(a)
        for p in sorted(OUT.glob('*.log')):
            # Only numeric traces with known scripts. Never include local paths or command lines.
            if 'Traceback' in p.read_text() or '/' in p.read_text():continue
            add(p)
        z.writestr('manifest.json',json.dumps(dict(sha256=manifest),indent=2))
    with zipfile.ZipFile(dest) as z:
        assert all(sha(z.read(k))==v for k,v in manifest.items())
    print(dest.name,dest.stat().st_size,digest(dest))

if __name__=='__main__':
    if sys.argv[1]=='pack':bundle(Path(sys.argv[2]))
    else:export(*sys.argv[1:])
