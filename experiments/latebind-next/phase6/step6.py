"""Explicit long schedule; a fresh state per run. No evaluation-set selection."""
from base6 import *
from fit3 import fingerprint,pack,compact,checkpoint,resume
from address import model,objective,extract,adam,check,save,CFG
from score3 import scores,legal,hidden
from fork4 import shared
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,time,resource,numpy as np,shutil

def hashbatch(data):
    h=hashlib.sha256()
    for a in data:h.update(a.tobytes())
    return h.hexdigest()
def state(seed):
    w=model('read',seed=seed)
    assert sum(x.size for x in w.values())==7082240
    return [w]+[{k:np.zeros_like(v) for k,v in w.items()} for j in range(2)]
def ids(S):return dict(zip(('w','m','v'),map(fingerprint,S)))
def advance(S,b,y,i,total):
    tick=time.perf_counter()
    loss,g=objective(S[0],'read',b,y,offset='mean')
    lr=lr_at(i,total,.0008)
    gn=adam(*S,g,y.size,i,lr)
    assert np.isfinite(loss+gn)
    return dict(step=i,lr=lr,loss=float(loss/y.size),gn=gn,batch=hashbatch((*b,y)),positions=int(sum(b[2]+1)),labels=y.size,
        seconds=time.perf_counter()-tick,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def batch(b,y,idx):return tuple(x[idx] for x in b),y[idx]
def validate(c,data):
    rows=train_rows(data,'H')
    b,y=pack(c,rows)
    assert b[0].shape==(len(rows),50) and np.all(b[1]==41) and np.all(b[2]==49)
    for (t,q,a,i,m,s,j,ns,loc),pos in zip(rows,y):
        assert extract(t,*pos)==a==loc[j] and ns[j] in q and pos[1]==pos[0]+1
    return b,y,rows
def smoke():
    c=codec()
    for p in [1,2]:
        S,M=pool(p)
        print(S,M,[(a,c.encode(a)) for a in S+M if len(c.encode(a))!=1],flush=True)
    pool(1)
    b,y,rows=validate(c,data4.build('train'))
    ix=np.unique(b[0])
    grad=check('read','mean')
    S=state(89)
    assert ids(S)==ids(state(89))
    w=S[0]
    t=time.time()
    r=rows[:64]
    z=shared(w,c,[x[:2] for x in r],2)
    el=time.time()-t
    assert np.array_equal(z,scores(w,'read','mean',c,r))
    keys,q,l,h=hidden(w,'read','mean',c,r)
    assert np.array_equal(keys[:,40],(h[:,40]+h[:,41])*.5)
    assert np.array_equal(keys[::2],keys[1::2])
    hist=[]
    path=OUT/'trial.npz'
    for j,idx in enumerate(plan(1,1,0),1):
        rec=advance(S,*batch(b,y,idx),j,512)
        hist.append(rec)
        print(j,rec['loss'],rec['seconds'],flush=True)
        if j==16:write(REP/'smoke.json',dict(grad=grad,reset=True,logits=True,positions=True,inference64=el,first16=hist))
    checkpoint(path,{},hist,ix,S)
    T=state(89)
    assert resume(path,{},T)==hist and ids(S)==ids(T)
    for state0 in [S,T]:advance(state0,*batch(b,y,plan(1,1,1)[0]),129,512)
    assert ids(S)==ids(T)
    write(REP/'replay.json',dict(replayed=True,seed=89,steps=129,seconds=sum(z['seconds'] for z in hist)))
    path.unlink()
if __name__=='__main__':smoke()
