from compare_runs import check_arm,steps
import sys,torch
from pathlib import Path
torch.set_num_threads(2)
d=Path(sys.argv[1])
a,b,c=[check_arm(d/k) for k in ('full','resume','control')]
for k in a['options']['arms']:
 for suffix in ('','-opt'):
  torch.testing.assert_close(a[k+suffix],b[k+suffix],rtol=0,atol=0)
  if k in c['options']['arms']:torch.testing.assert_close(a[k+suffix],c[k+suffix],rtol=0,atol=0)
for r,t,z in zip(*[steps(d/k) for k in ('full','resume','control')],strict=True):
 for field in ('batch_id','lr','seen','late','base','transformer'):assert r[field]==t[field]==z[field]
print('exact')
