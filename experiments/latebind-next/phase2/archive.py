"""Outputs only. No raw training data, prompts, generated text or credentials."""
from common import digest,ROOT,RUN
from shortcuts import OUT,REPORT
from panel import BASE,VAR,OTHER,params,job
import hashlib,zipfile,json,argparse
from pathlib import Path

def bundle(kind,dest):
    files={'vocab.json':RUN/'vocab.json'}
    meta={}
    if kind in ('base','offset','order'):
        for spec in {'base':BASE,'offset':VAR,'order':OTHER}[kind]:
            name=job(*spec)
            path=params(*spec)
            if path.parent==RUN:
                rec=json.loads((REPORT/'restored.json').read_text())[f'{spec[0]}-{spec[1]}']
            else:
                rec=json.loads((OUT/(name+'.train')).read_text())
            assert rec['sha256']==digest(path)
            files[name+'.npz']=path
            meta[name]=dict(mode=spec[0],seed=spec[1],offset=spec[2],order=spec[3],parameters=7082240)
    elif kind in ('mix','resume','replica'):
        modes=[('read',k) for k in ['generate','token','span','extract']]
        cases=[(m,h,11) for m,h in modes+[(m,'span') for m in ['post','multi','attention']]]
        if kind=='replica':
            cases=[(m,h,s) for m,h in modes for s in (23,47)]
        for m,h,s in cases:
            if kind=='resume' and m!='read': continue
            stem=f'mix-{m}-{h}-{s}'
            path=OUT/(stem+'.json')
            cfg=json.loads(path.read_text())
            w=path.with_suffix('.npz')
            assert digest(w)==cfg['sha256']
            if kind=='resume':
                f=w.with_suffix('.resume')
                files[f.name]=f
            else:
                files[w.name]=w
                if kind=='mix' and m=='read' and h in ('token','span'):
                    router=OUT/(stem+'-router.npz')
                    files[router.name]=router
            meta[stem]=cfg['meta']
    else: raise ValueError(kind)
    manifest=dict(phase='LateBind-Next 7M Phase II',kind=kind,models=meta,
       repository='https://github.com/xingzihai/LateBind/tree/research/latebind-next/experiments/latebind-next/phase2',
       sha256={k:digest(p) for k,p in files.items()})
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        for k,p in files.items(): z.write(p,k)
    with zipfile.ZipFile(dest) as z:
        for k in files: assert hashlib.sha256(z.read(k)).hexdigest()==manifest['sha256'][k]
    print(kind,dest.stat().st_size,digest(dest))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind')
    p.add_argument('archive',type=Path)
    args=p.parse_args()
    bundle(args.kind,args.archive)
