"""Synthetic CPU mechanism checks. No model weights or language data."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import csv
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent

def save(path,rows):
    with (OUT/(path+".csv")).open("w",newline="") as f:
        z=csv.DictWriter(f,fieldnames=list(rows[0])); z.writeheader();z.writerows(rows)

def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)

def matrix_step(M,k,v,alpha,beta,erase):
    prior=alpha*M
    return prior+np.outer(k,beta*(v-(k@prior if erase else 0.)))

def interference():
    # e1 stores e1, then a key at cosine c receives e2 repeatedly.
    rows=[]
    for d in (8,16,32):
        q,p=np.eye(d)[:2]
        u,v=np.eye(8)[:2]
        for c in [0.,.1,.5,.9,.99,1.]:
            k=q*c+p*np.sqrt(1-c*c)
            for erase in (False,True):
                M=np.outer(q,u)
                for j in range(1,65):
                    M=matrix_step(M,k,v,1.,1.,erase)
                    if j not in (1,64):continue
                    new=np.linalg.norm(k@M-v)
                    old=np.linalg.norm(q@M-u)
                    assert abs(new-(0. if erase else np.hypot(c,j-1)))<1e-11
                    assert abs(old-(c*np.hypot(c,1.) if erase else j*c))<1e-11
                    rows.append(dict(d=d,method='delta' if erase else 'add',cosine=c,writes=j,new_err=new,old_err=old,norm=np.linalg.norm(M)))
    save("pair",rows)

def streams():
    # The same 32 IDs, identical value updates, deterministic routing.
    rows=[]
    for seed in range(32):
        rng=np.random.default_rng(5200+seed)
        ids=np.concatenate([rng.permutation(32) for _ in range(32)])
        vals=unit(rng.normal(size=(len(ids),8)))
        target=np.zeros((32,8)); target[ids[-32:]]=vals[-32:]
        for d in (8,16,32):
            b=32//d
            keys=np.random.default_rng(12000+100*seed+d).normal(size=(b,d,d))
            for label,K in [('orth',np.linalg.qr(keys)[0]),('random',unit(keys))]:
                for erase in (False,True):
                    for a in (1.,.99):
                        M=np.zeros((b,d,8))
                        now=[];spill=[]
                        for i,v in zip(ids,vals):
                            h,r=divmod(i,d)
                            k=K[h,r]
                            M*=a
                            pre=M[h].copy()
                            M[h]=matrix_step(pre,k,v,1.,1.,erase)
                            now.append(np.sum((k@M[h]-v)**2))
                            # Per update, total change of all other readouts beyond pure decay.
                            diff=K[h]@(M[h]-pre)
                            diff[r]=0.
                            spill.append(np.sum(diff**2))
                        result=(K@M).reshape(32,8)
                        err=np.linalg.norm(target-result,axis=1)
                        if erase:
                            assert np.max(now)<1.e-23
                            if label=='orth' and a==1:assert np.max(err)<1.e-11
                        rows.append(dict(seed=seed,d=d,blocks=b,state_scalars=M.size,keys=label,alpha=a,method='delta' if erase else 'add',
                            read_rmse=np.sqrt(np.mean(err**2)),immediate_rmse=np.sqrt(np.mean(now)),
                            other_rms=np.sqrt(np.mean(spill)),frob=np.linalg.norm(M)))
    save('streams',rows)
    summary=[]
    for d in [8,16,32]:
        for keys in ['orth','random']:
            for a in [1.,.99]:
                for method in ['add','delta']:
                    s=[z for z in rows if (z['d'],z['keys'],z['alpha'],z['method'])==(d,keys,a,method)]
                    r=np.array([z['read_rmse'] for z in s])
                    summary.append(dict(d=d,keys=keys,alpha=a,method=method,n=len(s),mean_rmse=r.mean(),sd_rmse=r.std(ddof=1),
                                       immediate=np.mean([z['immediate_rmse'] for z in s]),spill=np.mean([z['other_rms'] for z in s])))
    save("summary",summary)

def growth():
    rows=[]
    # Generate an offline adversarial input independent of tested states.
    x=np.zeros(8);K=[]
    for t in range(65536):
        k=np.eye(8)[0] if t==0 else unit(np.array([-x[1],x[0],0,0,0,0,0,0]))
        K.append(k);x+=k
    for a in (1.,.99):
        for erase in (False,True):
            M=np.zeros((8,8));v=np.eye(8)[0]
            for t,k in enumerate(K,1):
                M=matrix_step(M,k,v,a,1.,erase)
                if t in (1,64,1024,4096,65536):
                    norm=np.linalg.norm(M)
                    if a==1. and erase:assert abs(norm-np.sqrt(t))<1.e-8
                    if a<1. and erase:assert norm <= 1/np.sqrt(1-a*a)+1.e-8
                    rows.append(dict(t=t,alpha=a,method='delta' if erase else 'add',norm=norm))
    save("growth",rows)
if __name__=="__main__": interference(); growth(); streams()
