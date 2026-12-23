from route import *
def sequential(X,Q,V):
    d=64
    R=np.eye(d)
    M=np.zeros((128,d))
    guarded=False
    K=[]
    flags=[]
    def clean(x,writing):
        r=R@x
        t=.8*np.clip((r@r-.09)/.08,0.,1.)
        if writing:t*=np.clip((.49-r@r)/.17,0.,1.)
        return x-t*r
    for i,(x,v) in enumerate(zip(X,V)):
        if i:
            close=X[:i]@x
            j=close.argmax()
            others=[l for l in range(i) if l!=j]
            if .82<close[j]<.97 and all(max(close[l],X[j]@X[l])<.4 for l in others):
                guarded=True
        k=phi(x if guarded else clean(x,True),2.4)
        d=k.copy()
        opponent=[l for l in range(i) if X[l]@x<.97]
        if guarded and opponent:
            j=max(opponent,key=lambda l:abs(K[l]@k))
            rho=k@K[j]
            e=K[j]-rho*k
            d=d-np.sign(rho)*min(.5,abs(rho)/max(np.linalg.norm(e),1e-10))*n(e)
        M+=np.outer(v-M@k,d)
        K.append(k)
        h=R@x
        R-=np.outer(h,h)/(.12+x@h)
        flags.append(guarded)
    return np.array([M@phi(q if guarded else clean(q,False),2.4) for q in Q]),flags
if __name__=='__main__':
    for kind in ('grid','pairs','same','iid'):
        X,Q,V,*_=draw(7221,8,kind=kind,q=.6,w=.6)
        y,u=route(X,Q,V)
        rows=[sequential(*a) for a in zip(X,Q,V)]
        assert np.array_equal(u,[r[1] for r in rows])
        err=abs(y-np.array([r[0] for r in rows])).max()
        print(kind,err)
        assert err<1e-9
