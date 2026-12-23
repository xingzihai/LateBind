"""Analytic reverse pass through a complete Cholesky chunk and memory.
Inputs in rows. Final queries can see all writes. Train two projections only.
"""
from lab import n,tr,save
from multiprocessing import Pool
import numpy as np

def unit(x):
    mag=np.linalg.norm(x,axis=-1,keepdims=True)
    assert mag.min()>1e-10
    z=x/mag
    return z,lambda h:(h-z*(h*z).sum(-1,keepdims=True))/mag
def sincode(x,g):
    if g==0:return x,lambda h:h
    z=8*g*x
    w,back=unit(np.sin(z))
    return w,lambda h:8*g*np.cos(z)*back(h)
def correct(x,u,write,band):
    f=(lambda z:np.tril(z,-1)) if write else (lambda z:z)
    a=f(x@tr(u))
    e=x-a@u
    r=(.49-(e*e).sum(-1,keepdims=True))/.17
    t=.8*np.clip(r,0,1) if write else .8
    if band:
        v=(e*e).sum(-1,keepdims=True)
        lo=np.clip((v-.06)/.08,0,1)
        hi=np.clip((.42-v)/.09,0,1) if write else np.ones_like(lo)
        t=.88*lo*hi
        deriv=.88*(hi*((lo>0)&(lo<1))/.08-lo*((hi>0)&(hi<1))/.09)
    z,b=unit(x-t*e)
    def backward(h):
        grad=b(h)
        de=-t*grad
        if band:
            de-=2*deriv*(grad*e).sum(-1,keepdims=True)*e
        elif write:
            de+=(1.6/.17)*((r>0)&(r<1))*(grad*e).sum(-1,keepdims=True)*e
        da=-f(de@tr(u))
        return grad+de+da@u, tr(da)@x-tr(a)@de
    return z,backward
def lift(X,Y,g,use,lam=.12):
    x,bx=unit(X)
    y,by=unit(Y)
    k,q=x,y
    if use:
        L=np.linalg.cholesky(x@tr(x)+lam*np.eye(x.shape[-2]))
        I=np.linalg.inv(L)
        U=I@x
        k,bk=correct(x,U,True,use=="band")
        q,bq=correct(y,U,False,use=="band")
    K,dk=sincode(k,g)
    Q,dq=sincode(q,g)
    def backward(i,j):
        a,b=dk(i),dq(j)
        if use:
            a,uk=bk(a)
            b,uq=bq(b)
            dx=tr(I)@(uk+uq)
            dL=-dx@tr(U)
            F=tr(L)@dL
            F=np.tril(F,-1)+.5*F*np.eye(F.shape[-1])
            a=a+dx+tr(I)@(F+tr(F))@I@x
        return bx(a),by(b)
    return K,Q,backward
def data(rng,B,R,S,sd=.4,initial=0.,kind='grid'):
    i,j=np.divmod(np.arange(16),4)
    a,b=rng.normal(size=(2,B,16,32))
    x=np.concatenate([a[:,i],b[:,j]],-1)@R
    if kind=='iid':x=np.concatenate([a,b],-1)@R
    if kind=='same':x=np.concatenate([a,np.repeat(b[:,:1],16,axis=1)],-1)@R
    p=rng.permuted(np.tile(np.arange(16),(B,1)),axis=1)
    t=rng.integers(16,size=B)
    y=p.argsort(-1)
    y[np.arange(B),t]=16
    k=x[np.arange(B)[:,None],np.column_stack((p,t))].copy()
    k[:,:16]+=initial*rng.normal(size=(B,16,64))
    k[:,-1]+=sd*rng.normal(size=(B,64))
    q=x@S+sd*rng.normal(size=x.shape)
    return k,q,y
def loss(P,batch,g,use,grad=True):
    x,y,t=batch
    K,Q,back=lift(x@P[0],y@P[1],g,use)
    A=np.linalg.inv(np.eye(17)+np.tril(K@tr(K),-1))
    Z=(Q@tr(K))@A
    ok=(Z.argmax(-1)==t)
    if not grad:return ok.mean(),ok.all(-1).mean(),ok[t==16].mean(),ok[t!=16].mean()
    pred=np.exp(12*(Z-Z.max(-1,keepdims=True)))
    pred/=pred.sum(-1,keepdims=True)
    ii=np.arange(len(t))[:,None],np.arange(16)[None,:],t
    ce=-np.log(pred[ii]).mean()
    pred[ii]-=1
    dD=(12/t.size)*pred@tr(A)
    dL=-np.tril(tr(Z)@dD,-1)
    dX,dY=back(tr(dD)@Q+(dL+tr(dL))@K,dD@K)
    return ce,np.stack([(tr(x)@dX).sum(0),(tr(y)@dY).sum(0)])
def train(args):
    seed,model=args
    rng=np.random.default_rng(seed)
    R,S=[np.linalg.qr(rng.normal(size=(64,64)))[0] for _ in range(2)]
    P=np.stack([np.eye(64)]*2)
    m=v=0
    rows=[]
    g0=2.4 if '24' in model else 2.
    use='band' if model.startswith('B') else model.startswith('P')
    for i in range(1,401):
        g=np.clip((i-100)/200,0.,1.)*g0
        ce,d=loss(P,data(rng,16,R,S),g,use)
        m=.9*m+.1*d
        v=.999*v+.001*d*d
        lr=.004 if i<=300 else .001
        P-=lr*m/(1-.9**i)/(np.sqrt(v/(1-.999**i))+1e-8)
        if i in (100,200,300,400):
            for sd,noise,kind in [(.25,0.,'grid'),(.6,0.,'grid'),(.6,.35,'grid'),(.6,0.,'iid'),(.6,0.,'same')]:
                a,b,c,e=loss(P,data(np.random.default_rng(seed+800000+i),192,R,S,sd,noise,kind),g,use,False)
                rows.append(dict(seed=seed,model=model,step=i,g=g,kind=kind,sd=sd,initial=noise,batch_ce=ce,acc=a,all=b,edit=c,keep=e))
    return rows
def check():
    rng=np.random.default_rng(27)
    P=np.stack([np.eye(64)]*2)
    batch=data(rng,4,np.eye(64),np.eye(64),sd=.6)
    errors=[]
    for use in ['band']:
        for g in (0.,2.,2.4):
            f,d=loss(P,batch,g,use)
            for _ in range(5):
                u=rng.normal(size=P.shape)/8
                h=1e-6
                delta=(loss(P+h*u,batch,g,use)[0]-loss(P-h*u,batch,g,use)[0])/(2*h)
                errors.append(abs(delta-(d*u).sum()))
    print('15 band directional checks, max abs',max(errors),flush=True)
    assert max(errors)<1e-6
if __name__=='__main__':
    check()
    with Pool(5) as pool:
        save('band.csv',(row for rows in pool.imap(train,[(s,m) for s in range(16201,16207) for m in ('C24','P24','B24','B20')]) for row in rows))
