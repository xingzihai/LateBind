"""Forward/reverse balanced tree vs. independent serial recurrence; directional FD."""
from rank1 import *
def tr(x):return x.swapaxes(-1,-2)
def dot(x,y):return np.sum(x*y,axis=tuple(range(1,x.ndim)))
def outer(x,y):return x[...,None]*y[...,None,:]
def sig(x):return 1/(1+np.exp(-x))

def tree(w,probe,erase):
    X,U,V,s,t=w
    a,b=sig(s),sig(t)
    K=unit(U)
    H=np.eye(K.shape[1],dtype=U.dtype)[None]-erase*b[:,None,None]*outer(K,K)
    A=a[:,None,None]*H;B=b[:,None,None]*outer(K,V)
    hist=[]
    while len(A)>1:
        hist.append((A,B))
        n=len(A)//2
        l,r=slice(0,2*n,2),slice(1,2*n,2)
        AA=A[r]@A[l];BB=A[r]@B[l]+B[r]
        if len(A)%2:
            AA=np.concatenate([AA,A[-1:]]);BB=np.concatenate([BB,B[-1:]])
        A,B=AA,BB
    out=A[0]@X+B[0]
    # loss=<probe,out> to keep directional checks well-conditioned
    dX=A[0].T@probe
    da=(probe@X.T)[None];db=probe[None]
    for A,B in reversed(hist):
        n=len(A)//2
        l,r=slice(0,2*n,2),slice(1,2*n,2)
        ga=np.empty_like(A);gb=np.empty_like(B)
        ga[l]=tr(A[r])@da[:n];gb[l]=tr(A[r])@db[:n]
        ga[r]=da[:n]@tr(A[l])+db[:n]@tr(B[l]);gb[r]=db[:n]
        if len(A)%2:ga[-1],gb[-1]=da[-1],db[-1]
        da,db=ga,gb
    ds=dot(da,H)*a*(1-a)
    dt=(dot(db,outer(K,V))-erase*a*dot(da,outer(K,K)))*b*(1-b)
    dK=b[:,None]*((db@V[...,None])[...,0]-erase*a[:,None]*((da+tr(da))@K[...,None])[...,0])
    dU=(dK-K*dot(K,dK)[:,None])/np.linalg.norm(U,axis=1,keepdims=True)
    dV=b[:,None]*(tr(db)@K[...,None])[...,0]
    return out,[dX,dU,dV,ds,dt]

def serial(w,probe,Q,erase):
    M,U,V,s,t=w;K=unit(U)
    dif=0.
    for k,v,q,a,b in zip(K,V,Q,sig(s),sig(t)):
        old=q@M
        y=b*(q@k)*(v-erase*a*(k@M))
        M=matrix_step(M,k,v,a,b,erase)
        dif=max(dif,np.max(np.abs(q@M-old-((a-1)*old+y))))
    return M,dif

def main():
    rows=[]
    rng=np.random.default_rng(98355)
    for d in [8,16,32]:
        for T in [1,17,256,1025]:
            w=[rng.normal(size=x) for x in [(d,8),(T,d),(T,8),(T,),(T,)]]
            w[3]+=4
            P=rng.normal(size=(d,8)); Q=unit(rng.normal(size=(T,d)))
            for erase in [0,1]:
                y64,g64=tree(w,P,erase)
                loss=lambda w:(tree(w,P,erase)[0]*P).sum()
                y,D=serial(w,P,Q,erase)
                cast=lambda x:x.astype('float32')
                w32=list(map(cast,w))
                y32,g32=tree(w32,cast(P),erase)
                ref32,d32=serial(w32,cast(P),cast(Q),erase)
                err=[]
                for _ in range(4):
                    h=[rng.normal(size=e.shape) for e in w]
                    delta=1e-5
                    obj=lambda sign:loss([x+sign*delta*z for x,z in zip(w,h)])
                    fd=(obj(1)-obj(-1))/(2*delta)
                    exact=sum(np.sum(x*z) for x,z in zip(g64,h))
                    err.append(abs(fd-exact)/max(1.,abs(fd),abs(exact)))
                rec=dict(d=d,T=T,method='delta' if erase else 'add',FD_scaled_max=max(err),
                    out64_max=np.max(abs(y-y64)),out32_max=np.max(abs(ref32-y32)),
                    fp_diff=np.max(abs(y32-y64)),fp_grad=max(np.max(abs(x-z)) for x,z in zip(g64,g32)),
                    read64_max=D,read32_max=d32)
                rows.append(rec)
                assert rec['FD_scaled_max']<1e-5 and rec['out64_max']<1e-11 and rec['out32_max']<1e-4
    save('checks',rows)
    print({k:max(r[k] for r in rows) for k in rows[0] if k not in ('d','T','method')})
if __name__=='__main__':main()
