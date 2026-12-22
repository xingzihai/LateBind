import json,sys,os,subprocess as sp,hashlib,concurrent.futures as cf,traceback
from pathlib import Path as P
R=P('repo').resolve();V=R/'LateBind-Coder-V3';O=P('../night35/received').resolve()
def one(job):
 g,s=job;tag='seed-'+str(s);d=O/g/tag;root=P('work')/(g+str(s));root.mkdir(exist_ok=True)
 for name,p in [('data',d.parent/'data'),(tag,d),('scopeprobe.jsonl',P('scopeprobe.jsonl').resolve()),*[(k+'.jsonl',d.parent/(k+'.jsonl')) for k in ['novel34','panel35','dev32','new33','extra33','reg32']]]:
  if not (root/name).exists():(root/name).symlink_to(p)
 try:
  with (root/'progress').open('a') as f:
   def run(*args):
    print(args,flush=True,file=f);sp.run(args,stdout=f,stderr=f,check=True)
   for name,h in json.load(open(d/'summary.json'))['sha256'].items():
    with open(d/name,'rb') as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==h
   if not (root/(tag+'-scopeprobe.jsonl')).exists():run(sys.executable,'-B',V/'evaluate34.py',root,tag,'scopeprobe','--device','cpu')
   for p in sorted(d.glob('snapshot-*.pt'),key=lambda p:int(p.stem.split('-')[1])):
    n=int(p.stem.split('-')[1])//1000000
    if n==100:continue
    names=[k for k in ['novel34','panel35','dev32','new33','extra33','reg32'] if not (root/(p.stem+'-'+k+'.jsonl')).exists()]
    if names:run(sys.executable,'-B',V/'evaluate34.py',root,tag,*names,'--snapshot',p,'--device','cpu')
  (root/'done').touch()
 except Exception:(root/'error').write_text(traceback.format_exc())
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(one,[(g,s) for s in range(2711,2716) for g in 'AFM']))
