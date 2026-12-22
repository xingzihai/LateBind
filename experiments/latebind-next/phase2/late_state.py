"""Late initial state, weighted writes and resets. Pure local synthetic external store."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import sqlite3,io,time
from threading import Event
from shortcuts import OUT,REPORT
from common import write

def combine(x,y):
    a,b=x
    c,d=y
    return c*a,c*b+d

def scan(a,b):
    # Work-efficient balanced tree. Odd lengths supported.
    if len(a)==1: return a,b
    n=len(a)//2*2
    ev=(a[:n:2],b[:n:2])
    od=(a[1:n:2],b[1:n:2])
    packed=combine(ev,od)
    left,right=scan(*packed)
    A,B=a.copy(),b.copy()
    A[1::2],B[1::2]=left,right
    k=len(A[2::2])
    if k:
        A[2::2],B[2::2]=combine((left[:k],right[:k]),(a[2::2],b[2::2]))
    return A,B

def run():
    rng=np.random.default_rng(559)
    T,K,D=127,8,16
    x=rng.normal(size=(T,D))
    keys=rng.normal(size=(K,D))
    z=x@keys.T/D**.5
    best=np.argsort(-z,axis=1)[:,:2]
    p=np.zeros((T,K))
    p[np.arange(T)[:,None],best]=1.
    w=(p/(1+np.exp(-z)))[:,:,None]
    decay=.95+.05/(1+np.exp(-x[:,0,None,None]))
    a=decay*(1-w)
    b=w*np.concatenate((x,np.ones((T,1))),axis=1)[:,None,:]
    # One explicit deletion and one overwrite. No inverse or division by the prefix gain.
    a[23,1]=0; b[23,1]=0
    a[41,2]=0; b[41,2]=np.r_[x[41],1.]
    state=rng.normal(size=(K,D+1))
    state[:,-1]=1.
    db=OUT/'synthetic-state.sqlite'
    with sqlite3.connect(db) as con:
        con.execute('create table if not exists records (id int primary key, rev int, payload blob)')
        con.execute('insert or replace into records values (1,1,?)',(state.tobytes(),))
    barrier=Event()
    def load_external():
        with sqlite3.connect(db) as con:
            rev,payload=con.execute('select rev,payload from records where id=1').fetchone()
        if not barrier.wait(30): raise TimeoutError()
        return rev,np.frombuffer(payload,dtype='d').reshape(K,D+1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=pool.submit(load_external)
        try:
            A,B=scan(a,b)
            assert not pending.done()
        finally: barrier.set()
        rev,init=pending.result()
    assert rev==1
    bound=A*init+B
    direct=[]
    h=state
    for ai,bi in zip(a,b):
        h=ai*h+bi
        direct.append(h)
    forward=float(np.max(abs(bound-direct)))
    # Adjoint recurrence r[t]=local[t]+a[t+1]*r[t+1].
    local=rng.normal(size=(T,K,D+1))
    rev_a=np.concatenate([np.zeros_like(a[:1]),a[:0:-1]],axis=0)
    _,adj=scan(rev_a,local[::-1])
    back=adj[::-1]
    shadow=np.zeros_like(state)
    grad=0.
    for i in range(T-1,-1,-1):
        shadow+=local[i]
        grad=max(grad,float(np.max(abs(shadow-back[i]))))
        shadow=a[i]*shadow
    # State-dependent routing counterexample. T(u)=(1-sigmoid(u))*u+sigmoid(u).
    def F(u): return (u+np.exp(u))/(1+np.exp(u))
    gap=float(abs(F(.5)-(F(0)+F(1))/2))
    assert max(forward,grad)<1e-10 and gap>.01
    result=dict(steps=T,slots=K,values=D,sparse_write=2,state_bytes=state.nbytes,
        effective_external_bytes=state.nbytes,sqlite_file_bytes=db.stat().st_size,
        max_forward_gap=forward,max_adjoint_gap=grad,midpoint_violation=gap,initial_version=rev)
    print(result)
    write(REPORT/'late-state.json',result)

if __name__=='__main__': run()
