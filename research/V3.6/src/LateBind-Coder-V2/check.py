import torch
from infer import prefill,check
from model import Model,N_PARAMS,CONTEXT
from dataset import rows,Codec
torch.set_num_threads(3)
torch.manual_seed(123)
c=Codec()
d=rows('test')
with torch.inference_mode():
    for name in ['late','transformer']:
        net=Model(name).eval()
        n=sum(p.numel() for p in net.parameters())
        assert n==N_PARAMS
        small=check(net,[d[0],max(d,key=lambda r:len(c.pair(r)[0]))])
        # A long synthetic sequence checks positions and caches only.
        x=torch.randint(5,2000,(1,CONTEXT))
        x[0,0]=1;x[0,2000]=2;x[0,-2]=3
        a=net(x)
        log,cache=prefill(net,x[:,:-1])
        err=max((log-a[:,-2]).abs().max().item(),(net.stream(x[:,-1],cache)-a[:,-1]).abs().max().item())
        assert err<.002,err
        print(name,n,'cached/causal errors',small,err,'length',CONTEXT)
