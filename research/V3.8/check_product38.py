import sys,torch
from product38 import product
from pathlib import Path
import json
torch.manual_seed(3800)
def test(device,dtype):
    d=dict(device=device,dtype=dtype)
    x=torch.rand(16,32,32,**d)
    x[0,0,:]=0
    x[1,19,:]=0
    x[2,::4,:]=0
    x[3,31,:]=0
    x[4,10,::2]=0
    x.requires_grad_()
    dy=torch.randn_like(x)
    y=x.cumprod(1)
    dx=torch.autograd.grad(y,x,dy)[0]
    out=product(x)
    grad=torch.autograd.grad(out,x,dy)[0]
    assert torch.equal(y,out)
    worst=(dx-grad).abs().max().item()
    assert worst<(2e-5 if dtype==torch.float32 else 1e-9)
    return worst
if __name__=='__main__':
    device=sys.argv[1]
    r={str(t):test(device,t) for t in [torch.float64,torch.float32]}
    z=torch.tensor([[.1,.2,0.,.4,0.,.5],[0.,0.,1.,0.,1.,0.]],dtype=torch.float64,requires_grad=True)
    r['double_gradcheck']=torch.autograd.gradcheck(product,(z,))
    print(r)
    Path('product-'+device+'.json').write_text(json.dumps(r)+'\n')
