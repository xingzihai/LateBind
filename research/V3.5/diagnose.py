from pathlib import Path as P
import sys,torch,json,re
sys.path.insert(0,'LateBind-Coder-V3')
from evaluate34 import load,run,codec,rows
from infer import prefill
from binding32 import names
torch.set_num_threads(2)
d=P('runs/v34-100m')
out=P('interventions');out.mkdir(exist_ok=True)
c=codec(d/'data')
net=load(d/'long','late','cpu')
ts=rows(d/'novel34.jsonl')
base=run({'late':net},c,ts)
old=rows(d/'scores/long-novel34.jsonl')
def save(name,x):
 with (out/name).open('x') as f:
  for r in x:print(json.dumps(r),file=f)
save('baseline.jsonl',base)
for a,b in zip(base,old,strict=True):
 for k in ('task','sig','id','split'):assert a[k]==b[k]
 for k in ('code','tokens','eos'):assert a['late'][k]==b['late'][k]
print('baseline exact')
torch.set_grad_enabled(False)
original=net.slots
def prompt(t):return torch.tensor([c.prompt(t)])
edits=dict(native=[],own=list(range(17)),perm=[],third=[14],numbers=[12,13,14],ops=[10,11],plans=list(range(9,17)),original=list(range(9)),joint=list(range(17)))
def force(t,tokens):
 v=net(torch.tensor([c.prompt(t)+tokens]))[0,len(c.prompt(t))-1:-1].log_softmax(-1)
 return [v[i,k].item() for i,k in enumerate(tokens)]
def teacher(t):
 a=t['body'];b=re.sub(r' and x % [0-9]+ != 0','',a)
 assert a!=b
 u,v=[c.encode(s,names(t['sig']))+[4] for s in (a,b)]
 i=next(k for k,(x,y) in enumerate(zip(u,v)) if x!=y)
 def part(ids):
  p=force(t,ids)[i:]
  return dict(tokens=ids[i:],length=len(p),logp=sum(p),mean=sum(p)/len(p),first_p=__import__('math').exp(p[0]))
 return dict(common=u[:i],keep=part(u),omit=part(v))
for edit,indices in edits.items():
 dest=[];tf=[]
 for i,t in enumerate(ts):
  if t['split'] not in ('ask34','math34'):continue
  donor=ts[i+3 if i%4==0 else i-3]
  assert donor['id']==t['id'] and donor['sig']==t['sig']
  net.slots=original
  first,normal=prefill(net,prompt(t));m=normal['m']
  _,other=prefill(net,prompt(donor));u=other['m']
  assert m.shape==u.shape==(1,5,17,64)
  def patch(h,sep,go):
   z=original(h,sep,go).clone()
   if edit=='perm':return z.flip(2)
   if edit!='native':z[:,:,indices]=(m if edit=='own' else u)[:,:,indices]
   return z
  net.slots=patch
  logits,state=prefill(net,prompt(t))
  initial=(first-logits).abs().max().item();ids=[];div=None
  for step in range(128):
   k=int(logits.argmax())
   if div is None:
    seq=old[i]['late']['tokens']+[4]
    prev=first if not step else before
    gap=(logits.softmax(-1)-prev.softmax(-1)).abs().max().item()
    if gap>1e-6:div=[step,gap]
    elif k!=seq[step]:div=[step,gap]
    elif k!=4:before=net.stream(torch.tensor([k]),normal)
   if k==4:break
   ids.append(k)
   logits=net.stream(torch.tensor([k]),state)
  dest.append(dict(id=t['id'],split=t['split'],sig=t['sig'],task=t['task'],mod='%' in t['body'],donor=donor['split'],delta=(m-u).norm(dim=-1).mean((0,1)).tolist(),first_div=div,first_max=initial,late=dict(tokens=ids,eos=k==4,code=t['sig']+'\n'+c.decode(ids,t['sig']))))
  if '%' in t['body']:tf.append(dict(id=t['id'],split=t['split'],**teacher(t)))
 save(edit+'.jsonl',dest);save('teacher-'+edit+'.jsonl',tf)
 print(edit,len(dest),len(tf),flush=True)
