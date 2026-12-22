"""Single process control. The only mathematical change is the endpoint normalization."""
import fit3
from fit3 import *
from address import norm_grad,outer,linear,attend_grad,recurrent_grad
from net import encode
from score3 import legal

def joint(logits,lens,targets):
    B,_,T=logits.shape
    a,b=legal(int(max(lens)))
    pair=logits[:,0,a]+logits[:,1,b]
    # Both special pairs are always legal. Padding has -inf logits.
    pair-=pair.max(axis=1,keepdims=True)
    exp=np.exp(pair)
    den=exp.sum(1,keepdims=True)
    p=exp/den
    gold=(a==targets[:,0,None])&(b==targets[:,1,None])
    assert np.all(gold.sum(1)==1) and np.isfinite(pair[gold]).all()
    loss=(np.log(den[:,0])-pair[gold]).sum(dtype='d')
    p[gold]-=1
    dl=np.zeros_like(logits)
    for k,index in enumerate((a,b)):
        ix=index[None,:]+np.arange(B)[:,None]*T
        dl[:,k]=np.bincount(ix.ravel(),weights=p.ravel(),minlength=B*T).reshape(B,T)
    return loss,dl

def train_objective(w,mode,batch,targets=None,cfg=CFG,offset="next"):
    x,lens,final=batch
    train=targets is not None
    h,(last,layers)=encode(w,mode,x,np.zeros_like(x),cfg,train)
    B,T,D=h.shape
    ii=np.arange(B)
    query=h[ii,final]
    k=(query@w['span']).reshape(B,2,D)
    # At a literal position use the state after the following character, or Q.
    idx=np.arange(T)
    addr=np.minimum(idx+(idx>=2),T-1)
    if offset=='next': keys=h[:,addr]
    elif offset=='now': keys=h
    elif offset=='mean': keys=(h+h[:,addr])*.5
    else: raise ValueError(offset)
    logits=(k@keys.swapaxes(1,2))*D**-.5
    logits=np.where(idx[None,None,:]<lens[:,None,None],logits,-np.inf)
    if not train:
        raise ValueError('Use unchanged phase II decoder')
    loss,dl=joint(logits,lens,targets)
    dl*=D**-.5
    dk=(dl@keys).reshape(B,-1)
    grad={'span':query.T@dk}
    g=np.zeros_like(h)
    # Last two address slots can coincide only under the masked suffix.
    if offset=='next': g[:,addr[:-1]]=dl.swapaxes(1,2)[:,:-1]@k
    else:
        g=dl.swapaxes(1,2)@k
        if offset=='mean':
            g*=.5
            g[:,addr[:-1]]+=g[:,:-1].copy()
    g[ii,final]+=dk@w['span'].T
    g,grad['final']=norm_grad(last,g)
    for i in reversed(range(cfg['layers'])):
        j=str(i)
        n,ca,cm,y,u,cb,z,v,gate,r=layers.pop()
        grad[j+'R']=outer(r,g)
        dr=linear(g,w[j+'R'].T)
        dz=dr*v*gate*(1+z*(1-gate))
        dv=dr*z*gate
        gw=np.concatenate([dz,dv],-1)
        grad[j+'G']=outer(u,gw)
        gu,grad[j+'b']=norm_grad(cb,linear(gw,w[j+'G'].T))
        g+=gu
        grad[j+'O']=outer(y,g)
        dy=linear(g,w[j+'O'].T)
        ds=attend_grad(cm,dy) if mode=='attention' else recurrent_grad(cm,dy)
        grad[j+'W']=outer(n,ds)
        gn,grad[j+'a']=norm_grad(ca,linear(ds,w[j+'W'].T))
        g+=gn
    grad['E']=np.zeros_like(w['E'])
    np.add.at(grad['E'],x,g)
    return loss,grad

def loss_fn(w,mode,batch,targets=None,cfg=CFG,offset='next'):
    if targets is None:return objective(w,mode,batch,cfg=cfg,offset=offset)
    return train_objective(w,mode,batch,targets,cfg,offset)

def test():
    rng=np.random.default_rng(4747)
    z=rng.normal(size=(3,2,18))
    lens=np.array([5,14,18])
    z=np.where(np.arange(18)<lens[:,None,None],z,-np.inf)
    targets=np.array([[1,1],[2,11],[14,15]])
    loss,dl=joint(z,lens,targets)
    diag=[]
    for idx in zip(*np.where(np.isfinite(z))):
        old=z[idx]; z[idx]=old+1e-6
        a=joint(z,lens,targets)[0]
        z[idx]=old-1e-6
        b=joint(z,lens,targets)[0]
        z[idx]=old
        diag.append(abs((a-b)/2e-6-dl[idx]))
    assert np.max(np.abs(dl.sum(2)))<1e-10 and not dl[~np.isfinite(z)].any()
    cfg=dict(CFG,width=8,layers=2,vocab=24,heads=2,ff=16)
    w=model('read',cfg,np.float64)
    batch=np.array([[1,3,9,11,4,15,5,0],[1,3,10,11,12,4,16,5]]),np.array([4,5]),np.array([6,7])
    y=np.array([[2,3],[1,1]])
    def f():return loss_fn(w,'read',batch,y,cfg,'mean')
    _,g=f()
    errors=[]
    for k,v in g.items():
        ix=np.unravel_index(np.argmax(abs(v)),v.shape)
        old=w[k][ix]
        w[k][ix]=old+1e-6
        upper=f()[0]
        w[k][ix]=old-1e-6
        lower=f()[0]
        w[k][ix]=old
        errors.append(float(abs((upper-lower)/2e-6-v[ix])/max(1,abs(v[ix]))))
    assert max(errors)<1e-5 and max(diag)<1e-7
    write(REP/'joint-check.json',dict(network=max(errors),logits=max(diag),logits_checked=len(diag),
          tensors_checked=len(errors),code=digest(Path(__file__))))
    print(max(errors),max(diag))
def run(seed):
    assert seed in SEED
    name=f'read-mean-B-{seed}-331-joint'
    d=OUT/name
    source=digest(Path(__file__))
    assert json.loads((REP/'joint-check.json').read_text())['code']==source
    d.mkdir(parents=True,exist_ok=True)
    marker=d/'method.json'
    if marker.exists():assert json.loads(marker.read_text())['sha256']==source
    else:write(marker,dict(sha256=source,loss='joint'))
    # Use the identical training loop, sampler, Adam and snapshot implementation in this process.
    original=fit3.objective
    try:
        fit3.objective=loss_fn
        fit3.train(name,checkpoint_every=0)
    finally:fit3.objective=original
if __name__=='__main__':
    if sys.argv[1]=='check':test()
    else:run(int(sys.argv[1]))
