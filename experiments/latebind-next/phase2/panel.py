"""CPU work queue. Run from the experiment root after verification. No shell evaluation."""
import os,sys,argparse,json,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from shortcuts import OUT,ROOT
from address import job,params
BASE=[(m,s,'next',227) for s in (11,23,47) for m in ('read','attention','post','multi')]
VAR=[(m,s,o,227) for s in (11,23,47) for o in ('now','mean') for m in ('read','post')]
OTHER=[(m,s,'next',r) for s,r in ((71,227),(11,901),(11,902)) for m in ('read','post','attention')]
def execute(spec):
    name=job(*spec)
    path=params(*spec)
    scope='full' if spec in BASE else 'short'
    def invoke(script,args,suffix):
        log=OUT/(name+suffix)
        print('start',name,script,flush=True)
        with log.open('a') as f:
            subprocess.run([sys.executable,'-u','phase2/'+script+'.py',*map(str,args)],cwd=ROOT,
                           check=True,stdout=f,stderr=subprocess.STDOUT)
    if path.parent==OUT and not (path.exists() and (OUT/(name+'.train')).exists()):
        invoke('address',spec,'.log')
    if not path.exists(): raise ValueError(str(path))
    invoke('diagnose',(*spec,scope),'.eval.log')
    print('done',name,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('panel',choices=['base','offset','other','remaining','all'])
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    specs=dict(base=BASE,offset=VAR,other=OTHER,remaining=VAR+OTHER,all=BASE+VAR+OTHER)[args.panel]
    if args.panel in ('all','base'):
        specs=[s for s in BASE if s[0] in ('read','attention')]+[s for s in BASE if s[0] not in ('read','attention')]+[s for s in specs if s not in BASE]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute,specs))
