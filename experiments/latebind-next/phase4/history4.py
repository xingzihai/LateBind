"""Read-only archive audit and actual clean Phase III restore."""
import os,tempfile,sys,zipfile,hashlib,json,subprocess,csv
from pathlib import Path
from common import ROOT,write,digest
R=ROOT/'phase4/reports'
def audit(folder):
    checks={}
    for ph in ('phase2','phase3'):
        for line in (ROOT/ph/'SHA256SUMS').read_text().splitlines():
            h,n=line.split()
            p=folder/n
            sha=hashlib.sha256()
            with p.open('rb') as f:
                while b:=f.read(2**20):sha.update(b)
            assert sha.hexdigest()==h
            with zipfile.ZipFile(p) as z:
                files=json.loads(z.read('manifest.json'))['sha256']
                for k,v in files.items():assert hashlib.sha256(z.read(k)).hexdigest()==v
            checks[n]=dict(sha=h,verified=len(files),versioned='user.library-file-version' in os.listxattr(p))
            print(n,'verified',flush=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get('LB4_RUN')) as temp:
        n='read-mean-B-11-331'
        for archive,items in [('Pilot',['vocab.json',n+'/model.npz',n+'/done.json']),('Records',['dev.jsonl','confirm.jsonl']+[f'read-mean-B-{s}-331/confirm/novel.npz' for s in (11,23,47)])]:
            with zipfile.ZipFile(folder/('LateBind-Next-III-'+archive+'.zip')) as z:
                for k in items:z.extract(k,temp)
        subprocess.run([sys.executable,__file__,'restore'],env=dict(os.environ,LATEBIND_RUN=temp,LB3_RUN=temp),check=True)
        write(R/'history.json',dict(files=checks,legacy=json.loads((Path(temp)/'result.json').read_text())))
def restore():
    from score3 import load_weight,objective,inputs,get,records,prepare,extract,OUT,unpack,arrays
    import numpy as np
    w=load_weight('read-mean-B-11-331')
    pairs=[r[:2] for r in list(records(get('dev'),'novel'))[:12]]
    answers=[extract(t,*pos) for (t,q),pos in zip(pairs,objective(w,'read',inputs(prepare('char'),pairs),offset='mean'))]
    assert answers[:4]==['州','阳，','宁','阳，'] and answers[8:]==['福州','济南','济南','福州']
    data=get('confirm')
    forms=list(csv.DictReader((ROOT/'phase3/reports/confirm-forms.csv').open()))
    summary=[]
    for seed in [11,23,47]:
        name=f'read-mean-B-{seed}-331'
        a=unpack(OUT/name/'confirm/novel.npz').reshape(256,2,2,2,8)
        for f in (1,2,3,4):
            inds=[i for i,d in enumerate(data) if d['form']==f]
            ev,_=arrays(a[inds])
            r=next(x for x in forms if x['model']==name and x['partition']=='form' and int(x['level'])==f)
            assert len(inds)==int(r['clusters'])
            for k in ('four','both','dual','changed','em'):assert int(ev[k].sum())==int(r[k])
            summary.append(r)
    out={k:sum(int(x[k]) for x in summary if x['level'] in ('2','4')) for k in ['dual','both']}
    assert out==dict(dual=734,both=6)
    write(OUT/'result.json',dict(dev=answers,forms=summary,went=out))
if __name__=='__main__':
    restore() if sys.argv[1]=='restore' else audit(Path(sys.argv[1]))
