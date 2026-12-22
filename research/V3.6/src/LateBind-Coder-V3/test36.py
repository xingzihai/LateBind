import torch,sys
from plan34 import model
from model import Recurrence
from infer import prefill
from speed import cache_bytes,select_active
from ragged34 import prefill_many,step_many
torch.set_num_threads(2)
torch.manual_seed(3891)
device=sys.argv[1]
torch.backends.cuda.matmul.allow_tf32=False
def equal(a,b):torch.testing.assert_close(a,b,atol=3e-4,rtol=2e-5)
for kind in ['pre9','pre17','scaled9','scaled17','S','Taux']:
 net=model(kind).to(device)
 assert sum(p.numel() for p in net.parameters() if p.requires_grad)==7137920
 x=torch.randint(5,2444,(3,134),device=device)
 x[:,0]=1;x[:,58]=2;x[:,79]=3
 net.train()
 y=net(x);loss=y.square().mean()
 if hasattr(net,'plan_logits'):loss=loss+net.plan_logits[:,:,:4].mean()
 loss.backward()
 assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
 net.eval()
 with torch.inference_mode():
  equal(y,net(x))
  t=x.clone();t[:,80:]=x[:,80:].flip(1)
  equal(net(t)[:,:80],y[:,:80])
  z,state=prefill(net,x[:,:80])
  equal(z,y[:,79])
  stream={'prompt':80}
  for i in range(80):streamout=net.stream(x[:,i],stream)
  equal(streamout,z)
  for i in [1,2,4]:
   if net.late:equal(stream[i]['h'],state[i]['h'])
  sizes=cache_bytes(state)//3
  assert sizes==(1024*(345 if kind.endswith('17') else 335) if net.late else 80*12800)
  select_active(state,[2,0])
  for i in range(80,134):equal(net.stream(x[[2,0],i],state),y[[2,0],i])
  vs=[x[0,:80].tolist(),x[1,30:80].tolist()]
  z,rag=prefill_many(net,vs)
  for i,seq in enumerate(vs):equal(z[i],prefill(net,torch.tensor([seq],device=device))[0][0])
  for j in range(80,84):
   z=step_many(net,x[:2,j],rag)
   for i,seq in enumerate(vs):
    a=torch.tensor([seq+x[i,80:j+1].tolist()],device=device)
    equal(z[i],net(a)[0,-1])
  print(kind,sizes,'passed')

