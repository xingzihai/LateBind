"""Causal single-stream reference and parallel Cholesky+triangular chunk.
The stream is not used inside block(). Scale columns of X with sqrt(w) to
gate the statistics. Caller controls document resets externally.
"""
from lab import n,phi
import numpy as np
def filter_addr(x,z,write):
    e=x-z
    t=.8*np.clip((.49-(e*e).sum(-1,keepdims=True))/.17,0.,1.) if write else .8
    return x-t*e
def stream(x,q,v,a,b,w,R,M,g,lam):
    y=[]
    for xi,qi,vi,ai,bi,wi in zip(x,q,v,a,b,w):
        h=R@xi
        k=phi(filter_addr(xi,xi-h,True),g)
        z=phi(filter_addr(qi,qi-R@qi,False),g)
        U=ai*M
        y.append(U@z)
        M=U+bi*np.outer(vi-U@k,k)
        R=R-wi*np.outer(h,h)/(lam+wi*(xi@h))
    return np.stack(y),R,M
def block(x,q,v,a,b,w,R,M,g,lam):
    T=len(x)
    I=np.eye(T,dtype=x.dtype)
    J=np.sqrt(w[:,None])*x
    L=np.linalg.cholesky(lam*I+(J@R)@J.T)
    U=np.linalg.solve(L,J@R)
    def ridge(z):
        return z-z@R+np.tril(z@U.T,-1)@U
    K=phi(filter_addr(x,ridge(x),True),g)
    Q=phi(filter_addr(q,ridge(q),False),g)
    # alpha_i>0 in this test, use cumulative log differences. Batched segments
    # with very long decay can use FP64 exponents or shorter chunks.
    logs=np.cumsum(np.log(a.astype(np.float64)))
    D=np.tril(np.exp(np.minimum(logs[:,None]-logs[None,:],0))).astype(x.dtype)
    p=np.exp(logs[:,None]).astype(x.dtype)
    A=I+np.tril((K@K.T)*D*b[:,None],-1)
    E=np.linalg.solve(A,b[:,None]*(v-p*(K@M.T)))
    Y=p*(Q@M.T)+np.tril((Q@K.T)*D,-1)@E
    return Y,R-U.T@U,p[-1]*M+(D[-1,:,None]*E).T@K
def run(data,g=2.4,lam=.12,chunk=0):
    x,q,v,a,b,w=data
    M=np.zeros((128,64),dtype=x.dtype)
    R=np.eye(64,dtype=x.dtype)
    if not chunk:return stream(*data,R,M,g,lam)
    ys=[]
    for i in range(0,len(x),chunk):
        y,R,M=block(*(z[i:i+chunk] for z in data),R,M,g,lam)
        ys.append(y)
    return np.vstack(ys),R,M

def check():
    rng=np.random.default_rng(6307)
    for dtype in (np.float32,np.float64):
        for T in (133,2049):
            x,q=n(rng.normal(size=(2,T,64)).astype(dtype))
            v=n(rng.normal(size=(T,128)).astype(dtype))
            a,b,w=rng.uniform(.9,1.,size=(3,T)).astype(dtype)
            w[::11]=0
            a[::11]=1
            b[::11]=0
            data=x,q,v,a,b,w
            expected=run(data)
            for size in ((1,7,32,64,133) if T==133 else (32,64)):
                actual=run(data,chunk=size)
                err=[float(abs(z-y).max()) for z,y in zip(expected,actual)]
                print(dtype.__name__,T,size,*err)
                assert max(err)<(4e-5 if dtype==np.float32 else 1.e-10)
            other=[z.copy() for z in data]
            for z in other:z[47:]=z[47:][::-1]
            diff=abs(run(data,chunk=64)[0][:47]-run(other,chunk=64)[0][:47]).max()
            print('future suffix change',diff)
            assert diff<1e-6
    from learn import check as grad
    grad()
    # check that causal block agrees with batched loss path
    from learn import lift
    x,q,v,a,b,w=[u[:17].copy() for u in data]
    a.fill(1)
    b.fill(1)
    w.fill(1)
    K,Q,_=lift(x[None],q[None],2.4,True)
    H=np.eye(len(x))+np.tril(K[0]@K[0].T,-1)
    y=Q[0]@K[0].T@np.linalg.solve(H,v)
    post=[np.vstack([z,z]) if z.ndim==2 else np.r_[z,z] for z in (x,q,v,a,b,w)]
    post[-1][17:]=0
    post[-2][17:]=0
    err=abs(y-run(post,chunk=13)[0][17:]).max()
    print('batched training / causal reference',err)
    assert err<1e-10
if __name__=='__main__':check()
