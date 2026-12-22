"""Share identical causal prefixes within a batch; no answer or reference enters this path."""
import numpy as np
from net import norm,linear,sigmoid,CFG
from address import inputs
def shared(w,codec,pairs,copies,alpha=.5):
    x,l,last=inputs(codec,pairs)
    batch,width=x.shape
    assert np.all(l==l[0]) and batch%copies==0 and np.all(last==width-1)
    t=l[0]+1
    n=batch//copies
    pre=x[::copies,:t]
    assert np.array_equal(x[:,:t],pre.repeat(copies,axis=0))
    boundary=pre.size
    d=CFG['width']
    h=w['E'][np.r_[pre.ravel(),x[:,t:].ravel()]]
    for j in map(str,range(CFG['layers'])):
        a,b,v=np.split(linear(norm(h,w[j+'a'])[0],w[j+'W']),3,-1)
        a=sigmoid(a)
        init=(1-a)*np.tanh(v)
        out=np.zeros_like(init)
        for count,part in [(n,slice(0,boundary)),(batch,slice(boundary,None))]:
            u=init[part].reshape(count,-1,d)
            r=a[part].reshape(count,-1,d)
            y=out[part].reshape(count,-1,d)
            if part.start:
                y[:,0]=end.repeat(copies,axis=0)
                u[:,0]+=r[:,0]*y[:,0]
            for k in range(1,u.shape[1]):
                y[:,k]=u[:,k-1]
                u[:,k]+=r[:,k]*y[:,k]
            end=u[:,-1]
        h=h+linear(sigmoid(b)*out,w[j+'O'])
        z,v=np.split(linear(norm(h,w[j+'b'])[0],w[j+'G']),2,-1)
        h=h+linear((sigmoid(z)*z)*v,w[j+'R'])
    h=norm(h,w['final'])[0]
    prefix=h[:boundary].reshape(n,t,d)
    query=h[boundary:].reshape(batch,-1,d)[:,-1]
    keys=(prefix[:,:-1]*alpha+prefix[:,np.arange(t-1)+(np.arange(t-1)>=2)]*(1-alpha))
    return ((query@w['span']).reshape(batch,2,d)@keys.repeat(copies,axis=0).swapaxes(1,2))*d**-.5
def test(n):
    from score4 import load,get,view,prepare,panels,scores,size,decode,REP,write,OUT
    import time
    w=load(n)
    data=get('dev')
    c=prepare('char')
    ref=opt=0.
    count=neq=wrong=peak=0
    for p in panels(n):
        rows=list(view(data[:7],p))
        for i in range(0,len(rows),48):
            sub=rows[i:i+48]
            t=time.monotonic()
            x=scores(w,'read','mean',c,sub)
            ref+=time.monotonic()-t
            t=time.monotonic()
            y=shared(w,c,[r[:2] for r in sub],size(p))
            opt+=time.monotonic()-t
            count+=len(x)
            if not np.array_equal(x,y):
                neq+=int((x!=y).sum());peak=max(peak,float(abs(x-y).max()))
                wrong+=sum(decode(r,f)[:2]!=decode(r,g)[:2] for r,f,g in zip(sub,x,y))
    result=dict(model=n,questions=count,reference=ref,fork=opt,peak=peak,unequal=neq,wrong=wrong)
    print(result)
    write(OUT/('fork-'+n+'.json'),result)
if __name__=='__main__':
    import sys
    test(sys.argv[1])
