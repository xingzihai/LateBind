from pathlib import Path as P
import json,subprocess as sp,time,sys,os,traceback,fcntl
lock=open('post.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cfg=json.load(open('protocol.json'))
def call(*args):
 cmd=[sys.executable,'-Bu',*map(str,args)]
 with open('logs/post-'+j,'a') as f:
  rc=sp.call(cmd,stdout=f,stderr=f,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
  print(json.dumps([time.time(),j,cmd,rc]),flush=True)
  if rc:raise RuntimeError(cmd)
def predict(dest,tag,name,snap=None):
 prefix=snap.stem if snap else tag
 if (dest/(prefix+'-'+name+'.jsonl')).exists():return
 call(v/'evaluate34.py',dest,tag,name,'--device','cpu',*(['--snapshot',snap] if snap else []))
while time.time()<cfg['deadline']:
 for j in cfg['order']:
  g=P(j[0]);tag='seed-27'+j[1:];d=g/tag;v=P('Bsrc' if j[0]=='B' else 'LateBind-Coder-V3')
  if not (d/'summary.json').exists() or any((g/(tag+k)).exists() for k in ['.ready','.error']):continue
  try:
   call(v/'verify34.py',g,tag,'--native-lr')
   call(v/'verify34.py',g,tag)
   for name in ['novel34','panel35','dev32','new33','extra33','reg32']:predict(g,tag,name)
   (g/(tag+'.ready')).touch()
  except Exception:(g/(tag+'.error')).write_text(traceback.format_exc())
  try:
   dest=g/('mid-'+tag);dest.mkdir(exist_ok=True)
   for name in ('data','novel34.jsonl',tag):
    if not (dest/name).exists():(dest/name).symlink_to('../'+name)
   snap=next(p for p in d.glob('snapshot*.pt') if 40000000<=int(p.stem.split('-')[1])<41000000)
   predict(dest,tag,'novel34',snap)
   (dest/'done').touch()
  except Exception:traceback.print_exc()
 time.sleep(30)
