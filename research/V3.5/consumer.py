import os,time,json,subprocess as sp,traceback,fcntl,sys,shutil
from pathlib import Path as P
lock=open('consumer.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cfg=json.load(open('protocol.json'))
kit='LateBind-V35-Overnight/'
ref=str(P('LateBind-Coder-V2').resolve().parent)
base=P('received');base.mkdir(exist_ok=True)
log=open('logs/cpu','a')
def call(*args,timeout=2400):
 a=list(map(str,args))
 rc=sp.call(a,stdout=log,stderr=sp.STDOUT,timeout=timeout)
 print(json.dumps(dict(time=time.time(),cmd=a,rc=rc)),flush=True)
 if rc:raise RuntimeError(a)
def pull(*paths):
 call('rsync','-aR','--timeout=120','-e','ssh -o BatchMode=yes -S '+str(P('ssh-runtime/master').resolve()),*['lb-gpu:LateBind/night35/./'+str(s) for s in paths],base)
def grade(*a):call('/usr/bin/python3','-I','-S','-B',*a)
def update():
 q=json.load(open(base/'state.json'))
 cur=json.load(open(base/'current.json'))
 txt=['# V3.5 每分钟状态',time.strftime('%F %T %z'),'最近记录 '+json.dumps(cur),'','|组|阶段|','|---|---|']
 for j,r in q.items():
  s=r['state']
  for k in ['ready','scored','error']:
   if (base/(j[0]+'/seed-27'+j[1:]+'.'+k)).exists():s=k
  txt.append('|'+j+'|'+s+'|')
 P('status.tmp').write_text('\n'.join(txt)+'\n');P('status.tmp').replace('STATUS.md')
 return q
def consume():
 pull('queue.jsonl','state.json','current.json','monitor.jsonl')
 for j,r in update().items():
  if r['state']!='verify':continue
  g=j[0];seed='27'+j[1:];tag='seed-'+seed;d=base/g
  d.mkdir(exist_ok=True)
  flag=d/(tag+'.scored')
  if (d/(tag+'.error')).exists():continue
  mid=d/('mid-'+tag)
  if flag.exists() and (mid/'scored').exists():continue
  ssh=['ssh','-S',str(P('ssh-runtime/master').resolve()),'-o','BatchMode=yes','lb-gpu']
  def exists(p):return sp.call(ssh+['test -f LateBind/night35/'+g+'/'+p])==0
  if not flag.exists():
   if exists(tag+'.error'):pull(g+'/'+tag+'.error');continue
   if not exists(tag+'.ready'):continue
   suites='novel34 panel35 dev32 new33 extra33 reg32'.split()
   pull(*[g+'/'+n for n in [tag,tag+'-verified.json',tag+'.ready',*[tag+'-'+s+'.jsonl' for s in suites]]])
   try:
    for name in suites:
     if name=='panel35':
      dest=d/'panel-scores'/tag
      if not (dest/'summary.json').exists():grade(kit+'panel_score.py',ref,'--raw',d/(tag+'-panel35.jsonl'),'--out',dest,'--arms',*json.load(open(d/tag/'settings.json'))['arms'])
     elif not (d/'scores'/(tag+'-'+name+'.json')).exists():
      if g=='B':grade('score.py',g,tag,name)
      else:grade(kit+'grade_orders.py',ref,d,g,cfg['hashes'][g],seed,name)
    flag.touch()
   except Exception:(d/(tag+'.error')).write_text(traceback.format_exc())
  if exists('mid-'+tag+'/done'):
   mid.mkdir(exist_ok=True)
   pull(g+'/mid-'+tag+'/snapshot-*-novel34.jsonl')
   shutil.copyfile(d/'novel34.jsonl',mid/'novel34.jsonl')
   if not list(mid.glob('scores/*.json')):grade('score.py',g,tag,'mid')
   (mid/'scored').touch()
 update()
while time.time()<cfg['deadline']:
 try:consume()
 except Exception:traceback.print_exc()
 time.sleep(60)
