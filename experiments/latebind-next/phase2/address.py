"""Address sensitivity. Same Phase I loss and derivative with variable read index."""
import time, json, resource
from shortcuts import OUT,REPORT
from common import digest,key
from pointer import model,inputs,address,extract
import argparse, random
from common import RUN,write
from net import init, encode, norm_grad, attend_grad, recurrent_grad, outer, linear, CFG, np
from pilot import adam, lr_at, save
from evaluate import examples, norm, score
from segmentation import prepare
from tokenizer import BOS, CTX, Q, A
from scenes import UNKNOWN, CONFLICT, cases

def objective(w,mode,batch,targets=None,cfg=CFG,offset="next"):
    x,lens,final=batch
    train=targets is not None
    h,(last,layers)=encode(w,mode,x,np.zeros_like(x),cfg,train)
    B,T,D=h.shape
    ii=np.arange(B)
    query=h[ii,final]
    k=(query@w['span']).reshape(B,2,D)
    # At a literal position use the state after the following character, or Q.
    idx=np.arange(T)
    addr=np.minimum(idx+(idx>=2),T-1)
    if offset=='next': keys=h[:,addr]
    elif offset=='now': keys=h
    elif offset=='mean': keys=(h+h[:,addr])*.5
    else: raise ValueError(offset)
    logits=(k@keys.swapaxes(1,2))*D**-.5
    logits=np.where(idx[None,None,:]<lens[:,None,None],logits,-np.inf)
    if not train:
        out=[]
        for (s,e),l in zip(logits,lens):
            i,j=np.triu_indices(l-2)
            ok=(j-i)<10
            i=np.r_[0,1,i[ok]+2]
            j=np.r_[0,1,j[ok]+2]
            z=np.argmax(s[i]+e[j])
            out.append((i[z],j[z]))
        return out
    logits-=logits.max(-1,keepdims=True)
    prob=np.exp(logits)
    denom=prob.sum(-1,keepdims=True)
    at=ii[:,None],np.arange(2)[None,:],targets
    loss=(np.log(denom[:,:,0])-logits[at]).sum(dtype='d')
    dl=prob/denom
    dl[at]-=1
    dl*=D**-.5
    dk=(dl@keys).reshape(B,-1)
    grad={'span':query.T@dk}
    g=np.zeros_like(h)
    # Last two address slots can coincide only under the masked suffix.
    if offset=='next': g[:,addr[:-1]]=dl.swapaxes(1,2)[:,:-1]@k
    else:
        g=dl.swapaxes(1,2)@k
        if offset=='mean':
            g*=.5
            g[:,addr[:-1]]+=g[:,:-1].copy()
    g[ii,final]+=dk@w['span'].T
    g,grad['final']=norm_grad(last,g)
    for i in reversed(range(cfg['layers'])):
        j=str(i)
        n,ca,cm,y,u,cb,z,v,gate,r=layers.pop()
        grad[j+'R']=outer(r,g)
        dr=linear(g,w[j+'R'].T)
        dz=dr*v*gate*(1+z*(1-gate))
        dv=dr*z*gate
        gw=np.concatenate([dz,dv],-1)
        grad[j+'G']=outer(u,gw)
        gu,grad[j+'b']=norm_grad(cb,linear(gw,w[j+'G'].T))
        g+=gu
        grad[j+'O']=outer(y,g)
        dy=linear(g,w[j+'O'].T)
        ds=attend_grad(cm,dy) if mode=='attention' else recurrent_grad(cm,dy)
        grad[j+'W']=outer(n,ds)
        gn,grad[j+'a']=norm_grad(ca,linear(ds,w[j+'W'].T))
        g+=gn
    grad['E']=np.zeros_like(w['E'])
    np.add.at(grad['E'],x,g)
    return loss,grad

def check(mode,offset):
    cfg=dict(CFG,width=8,layers=2,vocab=24,heads=2,ff=16)
    w=model(mode,cfg,np.float64)
    batch=np.array([[1,3,9,11,4,15,5,0],[1,3,10,11,12,4,16,5]]),np.array([4,5]),np.array([6,7])
    y=np.array([[2,3],[1,1]])
    _,g=objective(w,mode,batch,y,cfg,offset)
    peak=0.
    for name,z in g.items():
        pos=np.unravel_index(np.argmax(abs(z)),z.shape)
        old=w[name][pos]
        a=[]
        for sign in (1,-1):
            w[name][pos]=old+sign*1e-6
            a.append(objective(w,mode,batch,y,cfg,offset)[0])
        w[name][pos]=old
        e=abs((a[0]-a[1])/2e-6-z[pos])/max(1.,abs(z[pos]))
        peak=max(peak,float(e))
    assert peak<1e-5
    return peak

def job(mode,seed,offset='next',order=227):
    return f'{mode}-{seed}-{offset}-{order}'

def params(mode,seed,offset='next',order=227):
    if mode in ('read','attention') and seed in (11,23,47) and offset=='next' and order==227:
        return RUN/('pointer-'+mode+('' if seed==11 else f'-{seed}')+'.npz')
    return OUT/(job(mode,seed,offset,order)+'.npz')

def batches(order):
    rng=random.Random(227)
    training=rng.sample(list(examples('scenes-train')),8192)
    rows=[(r['text'],r['q'],r['refs'][0]) for r in training]
    blocks=[]
    for j in range(0,len(rows),512):
        part=sorted(rows[j:j+512],key=lambda r:len(r[0])+len(r[1]))
        blocks.extend(part[i:i+64] for i in range(0,len(part),64))
    (rng if order==227 else random.Random(order)).shuffle(blocks)
    return blocks

def run(mode,seed,offset='next',order=227):
    name=job(mode,seed,offset,order)
    path=params(mode,seed,offset,order)
    if path.parent==RUN: raise ValueError('use Phase I replay or existing weights')
    c=prepare('char')
    data=batches(order)
    w=model(mode,seed=seed)
    m,v=[{k:np.zeros_like(p) for k,p in w.items()} for _ in range(2)]
    meta=dict(mode=mode,seed=seed,offset=offset,order=order,parameters=sum(t.size for t in w.values()),
        batch_hash=key(json.dumps(data,ensure_ascii=False)),max_gradient_error=check(mode,offset),
        code=digest(__import__('pathlib').Path(__file__)),vocab=digest(RUN/'vocab.json'))
    assert meta['parameters']==7082240
    hist=[]
    resume=OUT/(name+'.resume')
    if resume.exists():
        with np.load(resume,allow_pickle=False) as z:
            assert json.loads(str(z['meta']))==meta
            hist=json.loads(str(z['history']))
            for prefix,state in zip('wmv',[w,m,v]):
                for k in w: state[k][...]=z[prefix+k]
    for step,b in enumerate(data,1):
        if step<=len(hist): continue
        t0=time.monotonic()
        x=inputs(c,[(t,q) for t,q,a in b])
        y=np.array([address(t,a) for t,q,a in b])
        z,g=objective(w,mode,x,y,offset=offset)
        lr=lr_at(step,len(data),.0008)
        gn=adam(w,m,v,g,y.size,step,lr)
        del g
        hist.append(dict(step=step,loss=z/y.size,lr=lr,norm=gn,inputs=int(sum(x[2]+1)),labels=int(y.size),
                    seconds=time.monotonic()-t0,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if step%16==0:
            print(name,step,hist[-1]['loss'],flush=True)
            if step<128:
                state={prefix+k:p for prefix,group in zip('wmv',[w,m,v]) for k,p in group.items()}
                save(resume,dict(**state,meta=json.dumps(meta),history=json.dumps(hist)))
            write(OUT/(name+'.history'),hist)
    save(path,w)
    write(OUT/(name+'.train'),dict(**meta,sha256=digest(path),inputs=sum(h['inputs'] for h in hist),
        labels=sum(h['labels'] for h in hist),seconds=sum(h['seconds'] for h in hist),peak_kib=max(h['peak_kib'] for h in hist)))
    resume.unlink(missing_ok=True)

if __name__=='__main__':
    import sys
    m,s,o,r=sys.argv[1:]
    run(m,int(s),o,int(r))
