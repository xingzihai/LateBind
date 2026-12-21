from pathlib import Path as P
import json,sys,time,subprocess as sp,shutil,fcntl,hashlib,os,traceback
lock=open('lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
py=sys.executable
cfg=json.load(open('protocol.json'))
now=time.time
deadline=cfg['deadline']
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
def dump(p,x):
 t=P(str(p)+'.tmp');t.write_text(json.dumps(x,indent=1));t.replace(p)
def event(j,state,**kw):
 v=dict(time=now(),job=j,state=state,**kw)
 with open('queue.jsonl','a') as f:print(json.dumps(v),file=f)
 jobs[j]=v;dump('state.json',jobs)
def gpu(*args):return sp.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True).strip()
jobs=json.load(open('state.json')) if P('state.json').exists() else {}
for j in cfg['order']:
 if j not in jobs:event(j,'queued')
def run(j,cmd):
 start=now()
 with open('logs/'+j+'.log','a') as out:
  p=sp.Popen(cmd,stdout=out,stderr=sp.STDOUT)
  try:
   while p.poll()==None:
    fs=sorted(d.glob('steps*'))
    line=sp.getoutput('tail -1 '+str(fs[-1])) if fs else ''
    try:r=json.loads(line)
    except:r={}
    health=gpu('--query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw,ecc.errors.uncorrected.volatile.total')
    speed=r.get('seen',0)/max(r.get('elapsed_s',1),.01)
    free=shutil.disk_usage('.').free
    info=dict(time=now(),job=j,pid=p.pid,step=r.get('step'),seen=r.get('seen'),input_s=speed,eta=now()+1e8/max(speed,1)-r.get('elapsed_s',0),gpu=health,free=free)
    dump('current.json',info)
    with open('monitor.jsonl','a') as f:print(json.dumps(info),file=f)
    if int(health.split(',')[-1]) or int(health.split(',')[0])>=88:
     P('HALT').touch();raise RuntimeError('hardware')
    if free<2e9 or now()>deadline-60 or any(isinstance(x,float) and not __import__('math').isfinite(x) for x in r.values()):raise RuntimeError('guard')
    try:p.wait(timeout=20)
    except sp.TimeoutExpired:pass
  finally:
   if p.poll()==None:
    p.terminate()
    try:p.wait(12)
    except sp.TimeoutExpired:p.kill();p.wait()
   event(j,'exit',cmd=cmd,code=p.returncode,wall=now()-start)
 return p.returncode
for j in cfg['order']:
 g=j[0];s=2700+int(j[1:]);root=P(g);d=root/f'seed-{s}'
 if (d/'summary.json').exists():
  if jobs[j]['state'] in ('running','exit','queued'):event(j,'verify')
  continue
 if jobs[j]['state']=='failed':continue
 try:
  if P('HALT').exists():break
  if g=='B' and not P('B.ready').exists():event(j,'unvalidated');continue
  if g in 'FM' and not P('packs.ready').exists():event(j,'missing_pack');continue
  costs=[v['wall'] for v in jobs.values() if v.get('wall',0)>600 and v['job'][0]==g]
  cost=max(costs)*1.3 if costs else 2700
  n=2 if j in ['F11','M12','F13','F14','F15'] else 1
  while gpu('--query-compute-apps=pid') and now()<cfg['stop_new']:time.sleep(30)
  if now()>=cfg['stop_new'] or now()+cost*n>deadline-5400 or shutil.disk_usage('.').free<5e9+n*1.3e9:event(j,'budget');continue
  assert gpu('--query-gpu=uuid')==cfg['uuid']
  assert sha(root/'data/manifest.json')==cfg['hashes'][g]
  for name,h in json.load(open(root/'data/manifest.json'))['hashes'].items():assert sha(root/'data'/name)==h
  for name,h in json.load(open('baseline.json'))['code'].items():assert sha(P('LateBind-Coder-V2' if name in ['train.py','model.py'] else 'LateBind-Coder-V3')/name)==h,name
  if g=='B':sp.run(['bash','gateB.sh'],check=True)
  cmd=[py,'-Bu',('Bsrc/train35.py' if g=='B' else 'LateBind-Coder-V3/train34.py'),'--pilot','--precision','amp','--data',str(root/'data'),'--out',str(d),'--seed',str(s),'--tokens','100000000','--interval','20000000','--batch-tokens','4096']
  for attempt in range(2):
   resume=['--resume'] if (d/'pair.pt').exists() else []
   event(j,'running',cmd=cmd+resume)
   rc=run(j,cmd+resume)
   if not rc:break
   if rc not in (-15,-9,143) or not (d/'pair.pt').exists() or now()+cost>deadline-5400:break
  assert not rc and (d/'summary.json').exists()
  event(j,'verify',wall=jobs[j]['wall'])
 except Exception:event(j,'failed',reason=traceback.format_exc())

