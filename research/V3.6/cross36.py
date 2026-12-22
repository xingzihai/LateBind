import sys,torch,json,re,numpy as np
from pathlib import Path as P
sys.path.insert(0,'repo/LateBind-Coder-V3')
from evaluate34 import load,codec,rows
from binding32 import names
torch.set_num_threads(2);torch.set_grad_enabled(False)
d=P('../runs/v34-100m')
c=codec(d/'data');net=load(d/'long','late','cpu')
ts=rows(d/'novel34.jsonl')
archive={};records=[]
for a,b in zip(ts[::4],ts[3::4],strict=True):
 assert a['id']==b['id'] and a['sig']==b['sig'] and a['body']==b['body']
 s=a['body'];z=re.sub(r' and x % [0-9]+ != 0','',s)
 if z==s:continue
 u,v=[c.encode(w,names(a['sig']))+[4] for w in [s,z]]
 k=next(i for i,(x,y) in enumerate(zip(u,v)) if x!=y)
 H={};M={};native={}
 for t in (a,b):
  key=t['split'];x=torch.tensor([c.prompt(t)+u[:k]])
  h=net.emb(x)
  for j,block in enumerate(net.blocks):
   h=block(h)
   if j==1:M[key]=net.slots(h,(x==2).long().argmax(1),(x==3).long().argmax(1))
  H[key]=h[:,-1:];native[key]=net(x)[0,-1]
 for p,h in H.items():
  for q,m in dict(M,off=None).items():
   delta=torch.zeros_like(h) if m is None else net.read(net.final(h),m)
   logits=torch.nn.functional.linear(net.final(h+delta),net.emb.weight)[0,0]
   if p==q:torch.testing.assert_close(logits,native[p],rtol=1e-4,atol=2e-5)
   idx=str(len(records))
   archive[idx]=logits.numpy();archive['read'+idx]=delta.flatten().numpy()
   records.append(dict(index=idx,id=a['id'],hidden=p,slots=q,common=u[:k],keep=u[k],omit=v[k],norm=delta.norm().item(),margin=(logits[u[k]]-logits[v[k]]).item(),top=logits.argmax().item()))
assert len(records)==108
np.savez_compressed('intervention.npz',**archive)
with open('intervention.jsonl','w') as f:
 for r in records:print(json.dumps(r),file=f)
for p in H:
 for q in [*M,'off']:
  a=[r['margin'] for r in records if r['hidden']==p and r['slots']==q]
  print(p,q,np.mean(a),sum(x>0 for x in a))
