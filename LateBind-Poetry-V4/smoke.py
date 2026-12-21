from generate import *
torch.set_num_threads(2)
torch.manual_seed(200)
with torch.inference_mode():
    m=load4()
    v3=load3()
    assert sum(p.numel() for p in m.parameters())==7137920
    for k in ['phone','tone','metre','style']:
        assert torch.equal(getattr(m,k),getattr(v3,k))
    print('7137920 parameters and exact V3 phonology')
    for name in names:
        n=2;L=len(layout(name))
        cue=tensorize(name,torch.tensor([controls(name,'思乡','清幽',0,'月雁客归'),controls(name)]))
        x=torch.randint(2,1800,(n,L));x[:,0]=0
        z=m(x,cue)[0]
        state=Stream(m,n,cue)
        err=max((state.tick(token)-z[:,i]).abs().max().item() for i,token in enumerate(x.T))
        assert err<.001,err
        for i in (0,1,3,4,5,6,7,L//2,L-2):
            part=m(x[:,:i+1],cue,last=True)[0]
            assert (part-z[:,i]).abs().max().item()<.001
        print(name,'causal OK, incremental error',err)
