import torch
from plan34 import PlanModel
from pathlib import Path
from compare_runs import check_arm,steps
import sys
torch.set_num_threads(3)
torch.manual_seed(133)
x=torch.tensor([[1,51,58,2,260,3,55,4]])
late=PlanModel().eval()
for k in ['R','R0','S']:
 m=PlanModel(k!='R0',k).eval()
 m.load_state_dict(late.state_dict(),strict=True)
 assert tuple(m.role_sign.shape)==(1,8,320) and m.role_sign.unique(dim=1).size(1)==8
 if k=='S':
  a=m(x);m.skip_plan=True
  torch.testing.assert_close(a,m(x),atol=0,rtol=0)
 else:
  m.role_sign.fill_(1)
  torch.testing.assert_close(late(x),m(x),atol=0,rtol=0)
if len(sys.argv)>1:
 a,b,c=map(Path,sys.argv[1:])
 l,r,v=map(check_arm,[a,b,c])
 for k in l['options']['arms']:
  torch.testing.assert_close(l[k],r[k],rtol=0,atol=0)
  torch.testing.assert_close(l[k+'-opt'],r[k+'-opt'],rtol=0,atol=0)
 torch.testing.assert_close(l['late'],v['late'],rtol=0,atol=0)
 for one,two,three in zip(steps(a),steps(b),steps(c),strict=True):
  assert one['batch_id']==two['batch_id']==three['batch_id']
  assert one['late']==two['late']==three['late']
print('accepted')
