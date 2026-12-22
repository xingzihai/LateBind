import json,hashlib,sys,time,subprocess as sp,shutil,fcntl,traceback,os
from pathlib import Path as P
V=P('src/LateBind-Coder-V3');old=P('../night35')
cfg=json.load(open('protocol.json'));py=sys.executable
lock=open('queue.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def log(j,stage,**kw):
 row=dict(task=j,stage=stage,time=time.time(),**kw)
 print(json.dumps(row),flush=True)
def command(j,cmd):
 with open('logs/'+j,'a') as out:
  log(j,'start',cmd=cmd)
  p=sp.Popen(cmd,stdout=out,stderr=sp.STDOUT)
  while p.poll()==None:
   try:p.wait(timeout=30)
   except sp.TimeoutExpired:
    gpu=sp.check_output(['nvidia-smi','--query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw,ecc.errors.uncorrected.volatile.total','--format=csv,noheader,nounits'],text=True).strip()
    log(j,'progress',gpu=gpu,free=shutil.disk_usage('.').free,pid=p.pid)
    if time.time()>=cfg['deadline']-180 or int(gpu.split(',')[-1]) or int(gpu.split(',')[0])>=87 or shutil.disk_usage('.').free<2e9:
     P('STOP').touch();p.terminate();p.wait()
 log(j,'exit',rc=p.returncode)
 if p.returncode:raise RuntimeError(cmd)
def setup(g):
 d=P(g)/'data';assert digest(d/'manifest.json')==cfg['hashes'][g]
 for k,h in json.load(open(d/'manifest.json'))['hashes'].items():assert digest(d/k)==h
def train(j,d,g,s,extra,test=False,stop=False,control=False):
 cmd=[py,'-Bu',str(old/'LateBind-Coder-V3/train34.py' if control else V/'train36.py'),'--pilot','--precision','amp','--data',g+'/data','--out',d,'--tokens',str(205000 if test else 100000000),'--interval',str(205000 if test else 20000000),'--seed',str(s)]
 if not control:cmd+=['--extra',*extra]
 if P(d,'pair.pt').exists():cmd+=['--resume']
 if stop:cmd+=['--stop-after','23']
 command(j,cmd)
def checkgate(k,extra):
 if P(k+'.ok').exists():return
 if k!='S':command('accept',[py,'-Bu',str(V/'test36.py'),'cuda'])
 run=P('checks'+k);run.mkdir(exist_ok=True)
 for name in ['full','resume','control']:
  d=str(run/name)
  if P(d,'summary.json').exists():continue
  if name=='resume' and not P(d,'pair.pt').exists():train('gate'+k,d,'F',3793,extra,True,True)
  train('gate'+k,d,'F',3793,extra,True,control=name=='control')
 command('gate'+k,[py,'-Bu',str(V/'consistent.py'),str(run)])
 P(k+'.ok').touch()
for j in cfg['order']:
 k,g=j[:2];s=int('27'+j[2:]);tag='seed-'+str(s);d=j+'/'+tag
 if P(d,'summary.json').exists():continue
 if time.time()>cfg['stop_new'] or P('STOP').exists() or shutil.disk_usage('.').free<5e9:break
 try:
  if sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise RuntimeError('occupied')
  setup(g)
  extra={'S':['S','Taux','base'],'P':['pre9','pre17','base']}[k]
  checkgate(k,extra)
  P(j).mkdir(exist_ok=True)
  for p in P(g).iterdir():
   if not (P(j)/p.name).exists():(P(j)/p.name).symlink_to('../'+str(p))
  train(j,d,g,s,extra)
  log(j,'trained')
 except Exception:
  log(j,'failure',trace=traceback.format_exc())
  if not P(k+'.ok').exists():break

