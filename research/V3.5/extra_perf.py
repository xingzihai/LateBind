import asyncio,torch,sys,json,random
from pathlib import Path as P
arm=sys.argv[1]
g=P('B' if arm in ('S','R') else 'A')
sys.path.insert(0,'Bsrc' if str(g)=='B' else 'LateBind-Coder-V3')
from speed34 import wave,load,sha,rows,codec,fixed
from infer import prefill
async def bench():
 torch.backends.cuda.matmul.allow_tf32=False
 torch.set_num_threads(3)
 d=g/('seed-'+sys.argv[2])
 m=load(d,arm)
 c=codec(g/'data')
 if arm=='S':
  x=torch.tensor([c.prompt(rows(g/'novel34.jsonl')[0])],device='cuda')
  a=prefill(m,x)[0];m.skip_plan=True
  torch.testing.assert_close(a,prefill(m,x)[0],atol=0,rtol=0)
 pool=[r for r in rows(P('runs/r1-v1/control/train.jsonl')) if r['group'] in ('list','sum','loop') and len(c.prompt(r))==26]
 random.Random(182).shuffle(pool)
 varying=rows(g/'novel34.jsonl')
 with open('perf'+sys.argv[2]+'/'+arm+'.jsonl','x') as f:
  def save(**kv):print(json.dumps(dict(arm=arm,sha256=sha(d/(arm+'.pt')),device=torch.cuda.get_device_name(),**kv)),file=f,flush=True)
  for n in [1,32,128]:
   for i in range(-2,6):
    x=torch.tensor([c.prompt(r) for r in pool[max(i+1,0)*n:max(i+1,0)*n+n]],device='cuda')
    assert x.shape==(n,26)
    torch.cuda.reset_peak_memory_stats()
    z=fixed(m,x,48)
    if i>=0:save(kind='fixed',batch=n,rep=i,length=26,peak=torch.cuda.max_memory_allocated(),**z)
  for length in (128,512,1024,2000):
   tail=[2]+c.encode('def solve(nums):',('nums',))+[3]
   motif=c.encode('Return the sum of squares for elements of nums that are positive. ',('nums',))
   x=torch.tensor([[1]+(motif*length)[:length-len(tail)-1]+tail],device='cuda')
   for i in range(-2,6):
    torch.cuda.reset_peak_memory_stats()
    z=fixed(m,x,48)
    if i>=0:save(kind='long',batch=1,rep=i,length=length,peak=torch.cuda.max_memory_allocated(),**z)
  for i in range(-2,6):
   torch.cuda.reset_peak_memory_stats()
   z=await wave(m,varying,c,128,record=True,mixed=True)
   if i>=0:save(kind='mixed',batch=128,rep=i,peak=torch.cuda.max_memory_allocated(),**z)
asyncio.run(bench())
