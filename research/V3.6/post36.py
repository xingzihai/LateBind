import json,sys,os,time,subprocess as sp,traceback,fcntl
from pathlib import Path as P
lock=open('post.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cfg=json.load(open('protocol.json'));v=P('src/LateBind-Coder-V3')
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(v))
from compare_runs import steps
from pair import sha
def call(program,*args):
 with open('logs/post-'+j,'a') as f:sp.run([sys.executable,'-Bu',v/program,d,tag,*args],stdout=f,stderr=f,check=True)
while time.time()<cfg['deadline']:
 for j in cfg['order']:
  tag='seed-27'+j[2:];d=P(j);r=d/tag
  if not (r/'summary.json').exists() or (d/'READY').exists() or (d/'ERROR').exists():continue
  try:
   call('verify34.py','--native-lr')
   call('verify34.py')
   old=P('../night35')/j[1]/tag
   a,b=steps(r),steps(old)
   for x,y in zip(a,b,strict=True):
    for key in ['batch_id','lr','source','nonpad','padded','seen','answers','step','late','base','transformer']:assert x[key]==y[key],(x['step'],key)
   import torch
   for arm in ['late','base','transformer']:
    m,n=[torch.load(z/(arm+'.pt'),map_location='cpu',weights_only=True) for z in [old,r]]
    torch.testing.assert_close(m,n,atol=0,rtol=0)
   (d/'exact').write_text(str(len(a)))
   for suite in ['novel34','panel35','dev32','reg32','new33','extra33']:
    if not (d/(tag+'-'+suite+'.jsonl')).exists():call('evaluate34.py',suite,'--device','cpu')
   (d/'READY').touch()
  except Exception:(d/'ERROR').write_text(traceback.format_exc())
 time.sleep(30)
