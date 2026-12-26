"""Private-only sealing metadata and batches of verified confirmation results."""
from archive6 import *
from freeze6 import frozen,cached,LOCK,PAN,size
from pathlib import Path
def bundle(label):
    weights=frozen()
    assert label in ['Seal','Records']
    files={'data/frozen.json':OUT/'frozen.json','data/fixed/freeze.json':LOCK}
    for f in ['lock.json','inputs.json','data.json','query-ready.json','gate.json']:
        files['data/fixed/'+f]=REP/f
    for p in sorted(DIR.glob('*.py')):files['data/fixed/code/'+p.name]=p
    for name in ['r50','r2575','recover4','last22','resume21','spool-failure-1','g1recover','query','freeze','confirm','stats']:
        f=OUT/(name+'.log')
        if f.exists():files['data/fixed/logs/'+f.name]=f
    if label=='Records':
        import gzip
        f=private/'questions.csv.gz'
        with gzip.open(f,'rb') as records:
            assert sum(1 for _ in records)==1+len(weights)*1024*sum(size(p) for p in PAN)
        files['data/private/'+f.name]=f
    tmp=private/('LB6-'+label+'.part')
    target=tmp.with_suffix('.zip')
    assert not target.exists() and not target.with_suffix('.zip.receipt').exists()
    with ZipFile(tmp,'w',compression=ZIP_STORED) as z:
        for k,p in files.items():z.write(p,k)
        z.writestr('manifest.json',json.dumps({k:digest(p) for k,p in files.items()},sort_keys=True))
    with TemporaryDirectory(dir=private) as td:
        d=Path(td)
        install(tmp,d,d/'cache')
        assert readj(d/'frozen.json')==weights and digest(d/'fixed/freeze.json')==digest(LOCK)
    os.replace(tmp,target)
    print('verified',label,len(weights),flush=True)
def blocks():
    weights=frozen()
    ns=sorted(weights)
    for j in range(0,len(ns),8):
        sub=ns[j:j+8]
        label='Confirm_'+'_'.join(sub)
        if (private/('LB6-'+label+'.zip.receipt')).exists():continue
        for n in sub:
            assert set(readj(OUT/n/'confirm512.json'))==set(PAN)
            assert not cached(n,weights[n])
        while len(list(private.glob('*.zip')))>=3:time.sleep(5)
        package(label)
if __name__=='__main__':
    if sys.argv[1]=='blocks':blocks()
    else:bundle(sys.argv[1])
