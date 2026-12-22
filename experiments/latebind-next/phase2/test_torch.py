"""Reference backend parity, including four losses and complete parameter gradients."""
import torch
import numpy as np
import torch_train as tt
import mixture as m
from shortcuts import REPORT,OUT
from common import write
from check_mix import Mini
def check(device):
    cfg=dict(m.CFG,width=8,layers=2,heads=2,ff=16,vocab=24)
    rows=[dict(text=t,q=q,a=a) for t,q,a in [('ABCABC','B','ABC'),('AA','DEF','A'),('XYZ','XY','XZ'),('FFF','D','信息不足')]]
    result={}
    for mode in cfg['models']:
        for head in m.HEADS:
            batch=m.pack(Mini(),rows,head)
            w=m.init_model(mode,11,cfg,np.float64)
            ref,n,g=m.objective(w,mode,batch,head,cfg)
            tw=tt.params(mode,11,device,cfg,np.float64)
            loss,n2=tt.objective(tw,mode,head,batch,cfg)
            loss.backward()
            e=abs(ref-loss.item())
            d=max(float(np.max(abs(x.grad.cpu().numpy()-g[k]))) for k,x in tw.items())
            assert n==n2 and e<1e-6 and d<1e-5,(mode,head,e,d)
            result[mode+'-'+head]=dict(loss_gap=float(e),max_abs_grad=d)
    print('parity',len(result),max(k['max_abs_grad'] for k in result.values()))
    write(OUT/('torch-parity-'+device+'.json'),dict(device=device,version=str(torch.__version__),cases=result))
if __name__=='__main__': check('cuda' if torch.cuda.is_available() else 'cpu')
