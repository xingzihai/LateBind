import torch,json,time,random,sys
from pathlib import Path as P
sys.path.insert(0,'src/LateBind-Coder-V3')
from speed34 import rows,sha,codec,load,fixed,select_active
from plan34 import model
from infer import prefill
from ragged34 import prefill_many,step_many
from torch.nn.functional import pad
now=time.perf_counter

def combine(a,b):
 for k,y in b.items():
  x=a[k]
  if isinstance(y,dict):
   if 'kv' in x:
    w=max(x['mask'].shape[-1],y['mask'].shape[-1])
    for z in x,y:
     n=w-z['mask'].shape[-1]
     z['mask']=pad(z['mask'],(n,0))
     z['kv']=tuple(pad(i,(0,0,n,0)) for i in z['kv'])
   combine(x,y)
  elif isinstance(y,tuple):a[k]=tuple(torch.cat(v,0) for v in zip(x,y,strict=True))
  else:a[k]=torch.cat((x,y),0)
 return a

@torch.inference_mode()
def serve(m,c,req,B,continuous,limit=128):
 active=[];answers=[None]*len(req);i=0;state=None;pref=0;waves=0
 sync=lambda:torch.cuda.synchronize() if m.emb.weight.is_cuda else None
 sync();start=now()
 while i<len(req) or active:
  if i<len(req) and len(active)<B and (continuous or not active):
   t=now();n=min(B-len(active),len(req)-i)
   prompts=[c.prompt(r) for r in req[i:i+n]]
   y,s=prefill_many(m,prompts)
   if active:
    logits=torch.cat((logits,y));combine(state,s)
   else:logits,state=y,s
   active.extend(dict(index=j,arrival=t-start,tokens=[]) for j in range(i,i+n));i+=n
   sync();pref+=now()-t;waves+=1
  token=logits.argmax(1);ids=token.tolist();stamp=now()-start;keep=[]
  for j,(out,x) in enumerate(zip(active,ids,strict=True)):
   if not out['tokens']:out['ttft_ms']=1000*(stamp-out['arrival'])
   if x!=4:out['tokens'].append(x)
   if x==4 or len(out['tokens'])>=limit:
    ix=out['index'];sig=req[ix]['sig'];out.update(eos=x==4,code=sig+'\n'+c.decode(out['tokens'],sig))
    out['ms']=1000*(now()-start-out['arrival']);answers[ix]=out
   else:keep.append(j)
  if not keep:active=[];state=None;continue
  if len(keep)!=len(active):
   select_active(state,keep);token=token[keep];active=[active[j] for j in keep]
  logits=step_many(m,token,state)
 sync();seconds=now()-start
 return dict(seconds=seconds,answers=answers,prefill_ms=pref*1000,prefills=waves)

def run(arm,seed=2711):
 torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
 g=P('SF'+str(seed)[2:] if arm in ('S','Taux') else 'PF'+str(seed)[2:])
 d=g/('seed-'+str(seed))
 if arm=='noloss':
  d=P('../night35/F')/d.name
  m=model(arm);f=d/(arm+'.pt')
  assert sha(f)==json.load(open(d/'summary.json'))['sha256'][f.name]
  m.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'));m=m.eval().cuda()
 else:m=load(d,arm)
 digest=sha(d/(arm+'.pt'))
 c=codec(g/'data');req=rows(g/'novel34.jsonl');assert len(req)==128
 if arm=='S':
  x=torch.tensor([c.prompt(req[0])],device='cuda')
  a=prefill(m,x)[0];m.skip_plan=True
  torch.testing.assert_close(a,prefill(m,x)[0],atol=0,rtol=0)
 pool=[r for r in rows(P('../night35/runs/r1-v1/control/train.jsonl')) if r['group'] in ('list','sum','loop') and len(c.prompt(r))==26]
 random.Random(182).shuffle(pool)
 dest=P('perf')/(str(seed)+'-'+arm+'.jsonl')
 if dest.exists():return
 tmp=dest.with_suffix('.tmp')
 with tmp.open('w') as f:
  def save(**kv):
   print(json.dumps(dict(arm=arm,seed=seed,sha256=digest,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),**kv),separators=(',',':')),file=f,flush=True)
  for n,length in [(1,26),(32,26),(128,26),*((1,k) for k in [128,512,1024,2000])]:
   for i in range(-2,6):
    if length==26:ids=[c.prompt(r) for r in pool[max(i+1,0)*n:max(i+1,0)*n+n]]
    else:
     tail=[2]+c.encode('def solve(nums):',('nums',))+[3]
     motif=c.encode('Return the sum of squares for elements of nums that are positive. ',('nums',))
     ids=[[1]+(motif*length)[:length-len(tail)-1]+tail]
    x=torch.tensor(ids,device='cuda');assert x.shape==(n,length)
    torch.cuda.reset_peak_memory_stats()
    z=fixed(m,x,48)
    if i>=0:save(kind='fixed',batch=n,rep=i,length=length,**z)
  for n in [128,32,1]:
   serve(m,c,req[:n],n,False)
   for i in range(6):
    for cont in ([False,True] if n>1 else [False]):
     torch.cuda.reset_peak_memory_stats()
     r=serve(m,c,req*(2 if cont and n==128 else 1),n,cont)
     save(kind='continuous' if cont else 'mixed',batch=n,rep=i,**r)
 tmp.rename(dest)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
