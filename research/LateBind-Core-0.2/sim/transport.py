"""Synthetic Core 0.1 diagnostics. No GPU, language data or GitHub modules."""
import numpy as np, csv
from pathlib import Path
dst=Path(__file__).resolve().parent
def write(name,rows):
    with (dst/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def vec(M,k):return (M@k[...,None])[...,0]
def outer(v,k):return v[...,None]*k[...,None,:]
def serial(M,k,q,v,a,b):
    m=[]
    for i in range(k.shape[1]):
        U=a[:,i,None,None]*M
        M=U+outer(b[:,i,None]*(v[:,i]-vec(U,k[:,i])),k[:,i])
        m.append(vec(U,q[:,i]))
    return M,np.stack(m,axis=1)
def block(M,k,q,v,a,b,length,chunk=32):
    # Both all-read and last-only formulas, sharing the same triangular write solve.
    N,T,_=k.shape;rows=np.arange(N);last=length-1
    allm=[];only=np.zeros_like(v[:,0]);sub=only.copy();post=only.copy()
    for t in range(0,T,chunk):
        s=slice(t,t+chunk);K,Q,V,A,B=[x[:,s] for x in (k,q,v,a,b)]
        l=K.shape[1];low=np.tri(l,k=-1,dtype=bool)
        L=np.cumprod(np.where(low,A[:,:,None],np.ones((),a.dtype)),axis=1)
        p=A.cumprod(axis=1)
        S=np.tril((K@K.transpose(0,2,1))*L*B[:,:,None],-1)
        rhs=B[:,:,None]*(V-p[:,:,None]*(K@M.transpose(0,2,1)))
        D=np.linalg.solve(S+np.eye(l,dtype=a.dtype),rhs)
        read=p[:,:,None]*(Q@M.transpose(0,2,1))+((Q@K.transpose(0,2,1))*np.tril(L,-1))@D
        allm.append(read)
        end=p[:,-1,None,None]*M+(D*L[:,-1,:,None]).transpose(0,2,1)@K
        ids=rows[(last>=t)&(last<t+l)]
        if len(ids):
            j=last[ids]-t
            qq=Q[ids,j]
            coef=vec(K[ids],qq)*L[ids,j]*(np.arange(l)[None,:]<j[:,None])
            only[ids]=p[ids,j,None]*vec(M[ids],qq)+vec(D[ids].transpose(0,2,1),coef)
            post[ids]=vec(end[ids],qq)
            sub[ids]=post[ids]-D[ids,j]*(K[ids,j]*qq).sum(1,keepdims=True)
        M=end
    return M,np.concatenate(allm,axis=1)[rows,last],only,sub,post
def check_prefill():
    results=[]
    for dt in (np.float32,np.float64):
        rng=np.random.default_rng(431)
        for T in (1,7,31,32,33,74,127,256,511,512):
            for j in range(3):
                N=6;norm=lambda *shape:rng.normal(size=shape).astype(dt)
                M=norm(N,128,64)*.05
                k=unit(norm(N,T,64));q=k.copy() if j==1 else unit(norm(N,T,64))
                v=np.tanh(norm(N,T,128));a=rng.uniform(.94,1,(N,T)).astype(dt);b=rng.uniform(0,1,(N,T)).astype(dt)
                if j==1:a.fill(1);b.fill(1)
                if j==2:
                    a[:,::11]=0; b[:,::17]=0
                    k[:,::3]=k[:,0:1].copy()
                lengths=np.array([T,max(1,T-1),min(T,31),min(T,32),min(T,33),max(1,T//2)])
                pad=np.arange(T)[None,:]>=lengths[:,None]
                a[pad]=1;b[pad]=0
                end,out=serial(M,k,q,v,a,b)
                ref=out[np.arange(N),lengths-1]
                e,full,only,sub,post=block(M,k,q,v,a,b,lengths)
                err=lambda t,m:float(np.max(abs(t-m)))
                results.append(dict(dtype=dt.__name__,T=T,variant=j,batch=N,M=err(end,e),full=err(ref,full),
                    last_direct=err(ref,only),last_sub=err(ref,sub),post_is_not_pre=err(ref,post)))
    for dt in ('float32','float64'):
        vals={key:max(x[key] for x in results if x['dtype']==dt) for key in ['M','full','last_direct','last_sub','post_is_not_pre']}
        print('prefill',dt,vals);assert max(list(vals.values())[:4])<(2e-5 if dt=='float32' else 1e-12)
    write('prefill.csv',results)
def decomposition():
    # Two donor M at boundary, two fixed receiver suffixes. logits before positive RMS factor.
    rows=[]
    for dt in (np.float32,np.float64):
        rng=np.random.default_rng(432)
        for n in (0,1,7,31,63,127):
            N=16;normal=lambda *s:rng.normal(size=s).astype(dt)
            M=normal(2,N,128,64)*.05;W=normal(256,128)/np.sqrt(dt(128));gamma=rng.uniform(.5,1.5,256).astype(dt)
            e=normal(N,256)*.02*gamma;w=e@W
            H=normal(2,N,256)*.05;u=[];d=[];Y=[];Z=[];flow=[]
            for i in range(2):
                k=unit(normal(N,n,64));v=np.tanh(normal(N,n,128))
                a=rng.uniform(.95,1,(N,n)).astype(dt);b=rng.uniform(0,1,(N,n)).astype(dt)
                if n>1:a[0,n//2]=0
                q=unit(normal(N,64));r=rng.uniform(0,1,(N,1)).astype(dt);a0=rng.uniform(.9,1,(N,1)).astype(dt)
                # Recompute directly for all donor/recipient paths; zero M supplies affine term.
                def carry(A):
                    for l in range(n):
                        U=a[:,l,None,None]*A
                        A=U+outer(b[:,l,None]*(v[:,l]-vec(U,k[:,l])),k[:,l])
                    return A
                def hidden(A):return H[i]+(r*a0*vec(carry(A),q))@W.T
                def inner(x,y):return (x*y).sum(1)
                val=[hidden(M[j]) for j in [0,1]]
                Y.append([inner(e,x) for x in val])
                Z.append([inner(e,x)/np.sqrt((x*x).mean(1)+1.e-6) for x in val])
                d.append(inner(e,hidden(np.zeros_like(M[0]))))
                u0=q*r*a0
                for l in range(n-1,-1,-1):
                    u0=a[:,l,None]*(u0-b[:,l,None]*inner(k[:,l],u0)[:,None]*k[:,l])
                u.append(u0)
            F=lambda A,B:inner(w,vec(A,B))
            blockerr=max(np.max(abs(Y[i][j]-d[i]-F(M[j],u[i]))) for i in [0,1] for j in [0,1])
            res=Y[0][0]-Y[1][1]-(d[0]-d[1])-F(M[0]-M[1],(u[0]+u[1])/2)-F((M[0]+M[1])/2,u[0]-u[1])
            assert (np.sign(Y)==np.sign(Z)).all()
            rows.append(dict(dtype=dt.__name__,steps=n,quadruples=N,matrix_residual=blockerr,decomposition_residual=np.max(abs(res))))
    for dt in ['float32','float64']:
        mx=max(max(r['matrix_residual'],r['decomposition_residual']) for r in rows if r['dtype']==dt)
        print('transport',dt,mx);assert mx<(1e-5 if dt=='float32' else 1e-12)
    write('transport.csv',rows)
if __name__=='__main__':check_prefill();decomposition()
