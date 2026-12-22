from train37 import *
from train36 import batches
from ragged34 import prefill_many,step_many
from speed import select_active
from infer import prefill
setup()
torch.manual_seed(3794)
for k in ARMS['mix']+ARMS['O']:
    m=make(k).cuda()
    x=torch.randint(5,2444,(3,122),device='cuda')
    x[:,0]=1;x[:,58]=2;x[:,79]=3
    with torch.no_grad():
        m.trace=True
        z=m(x)
        v,p=m.version,m.plan_logits
        t=x.clone();t[:,80:]=17
        torch.testing.assert_close(z[:,:80],m(t)[:,:80],rtol=0,atol=0)
        for a,b in [(v,m.version),(p,m.plan_logits)]:torch.testing.assert_close(a,b,rtol=0,atol=0)
        m.trace=False;m.eval()
        b=model('base' if m.late else 'transformer').cuda().eval()
        b.load_state_dict(m.state_dict())
        assert torch.equal(z,m(x)) and torch.equal(z,b(x))
        prompts=[x[0,:80].tolist(),x[1,30:80].tolist()]
        y,cache=prefill_many(m,prompts)
        select_active(cache,[1])
        u=step_many(m,x[1:2,80],cache)
        torch.testing.assert_close(u,m(x[1:2,30:81])[:,-1],rtol=2e-5,atol=3e-4)
        assert sum(p.numel() for p in m.parameters())==7137920
    print(k,'passed')
g=batches(P('data'),3794,4096)
a,_=stream(P('data'),3794,'P1',None)
for i in range(128):
    s,x,y,t=g(i)
    src,u,v,w,_=a(i,0,0)
    assert src==s and torch.equal(x,u) and torch.equal(y,v) and torch.equal(t,w[:,:8])
print('P1 batches exact')
