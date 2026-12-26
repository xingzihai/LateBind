"""Core 0.2 final-FFN insertion. Synthetic PyTorch-free VJP and causal checks.
Delta here is the output of read and back-projection; gradient to delta is tested.
"""
import numpy as np
from pathlib import Path
import csv
def ffn(X,n,A,B,C):
    i=1/np.sqrt((X*X).mean(1,keepdims=True)+1e-6)
    t=X*i; u=t*n;p=u@A;z=u@B;s=1/(1+np.exp(-p))
    r=s*p*z
    def vjp(g):
        h=g@C.T
        L=h*z*s*(1+p*(1-s));R=h*s*p
        U=L@A.T+R@B.T
        H=U*n
        dx=i*(H-t*(H*t).mean(1,keepdims=True))
        return dx,(U*t).sum(0),u.T@L,u.T@R,r.T@g
    return r@C,vjp
def target(params,eta,post,g):
    y,R0,R1,n,A,B,C=params
    R=R1 if post else R0
    z,back=ffn(y+eta*R,n,A,B,C)
    out=y+R+z
    dx,*dw=back(g)
    dr=g+eta*dx;zero=np.zeros_like(dr)
    return (out*g).sum(),[g+dx,zero if post else dr,dr if post else zero,*dw],out
def run():
    rng=np.random.default_rng(2503)
    rows=[]
    for scale in [0.,.05,1.]:
        m,d,h=9,256,964
        P=[rng.normal(size=(m,d)),*[scale*rng.normal(size=(m,d)) for _ in range(2)],np.ones(d),
          rng.normal(size=(d,h))/np.sqrt(d),rng.normal(size=(d,h))/np.sqrt(d),rng.normal(size=(h,d))/np.sqrt(h)]
        g=rng.normal(size=(m,d))/np.sqrt(m*d)
        for eta in [0,1]:
            for post in [0,1]:
                l,grad,out=target(P,eta,post,g)
                new=[v.astype('f') for v in P]
                _,grad32,o32=target(new,eta,post,g.astype('f'))
                forward=float(abs(out-o32).max())
                back=max(float(abs(x-y).max()) for x,y in zip(grad,grad32))
                direct=np.concatenate([target([v[i:i+1] if j<3 else v for j,v in enumerate(P)],eta,post,g[i:i+1])[2] for i in range(m)])
                last_only=float(abs(direct-out).max())
                if scale==0:np.testing.assert_allclose(out,target(P,0,0,g)[2])
                for rep in range(5):
                    V=[rng.normal(size=v.shape)/np.sqrt(v.shape[0] if v.ndim>1 else 1) for v in P]
                    fd=lambda k:target([v+k*t for v,t in zip(P,V)],eta,post,g)[0]
                    ref=(fd(1e-5)-fd(-1e-5))/2e-5
                    ad=sum((v*t).sum() for v,t in zip(V,grad))
                    err=abs(ref-ad)/max(1,abs(ref),abs(ad))
                    rows.append(dict(scale=scale,inside=eta,post=post,rep=rep,fd=err,fp32_out=forward,fp32_grad=back,last=last_only))
    for k,tol in [('fd',1e-7),('fp32_out',2e-5),('fp32_grad',2e-5),('last',1e-12)]:
        mx=max(x[k] for x in rows);print(k,mx);assert mx<tol
    with Path(__file__).with_suffix('.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
