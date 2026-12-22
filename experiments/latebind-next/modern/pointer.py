"""Exploratory, extractive-only QA. Does address supervision help on short names?"""
import argparse, random
from common import RUN,write
from net import init, encode, norm_grad, attend_grad, recurrent_grad, outer, linear, CFG, np
from pilot import adam, lr_at, save
from evaluate import examples, norm, score
from segmentation import prepare
from tokenizer import BOS, CTX, Q, A
from scenes import UNKNOWN, CONFLICT, cases

def model(mode,cfg=CFG,dtype=np.float32,seed=11):
    w=init(mode,seed,cfg,dtype)
    d=cfg['width']
    w['span']=(np.random.default_rng(111+seed).standard_normal((d,2*d))*.02).astype(dtype)
    return w

def inputs(c,rows):
    # 0 and 1 are sentinel addresses; 2..n+1 are literal character addresses.
    seq=[]
    lens=[]
    for t,q in rows:
        ids=c.encode(t)
        assert len(ids)==len(t)
        seq.append([BOS,CTX]+ids+[Q]+c.encode(q)+[A])
        lens.append(len(ids)+2)
    x=np.zeros((len(rows),max(map(len,seq))),dtype=np.int32)
    assert x.shape[1]<=CFG['context']
    for i,s in enumerate(seq): x[i,:len(s)]=s
    return x,np.array(lens),np.array(list(map(len,seq)))-1

def address(text,answer):
    if answer==UNKNOWN: return 0,0
    if answer==CONFLICT: return 1,1
    k=text.index(answer)+2
    return k,k+len(answer)-1

def extract(text,i,j):
    if i==j==0: return UNKNOWN
    if i==j==1: return CONFLICT
    assert 2<=i<=j<len(text)+2
    return text[i-2:j-1]

def objective(w,mode,batch,targets=None,cfg=CFG):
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
    keys=h[:,addr]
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
    g[:,addr[:-1]]=dl.swapaxes(1,2)[:,:-1]@k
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

def check(mode):
    cfg=dict(CFG,width=8,layers=2,vocab=24,heads=2,ff=16)
    w=model(mode,cfg,np.float64)
    batch=np.array([[1,3,9,11,4,15,5,0],[1,3,10,11,12,4,16,5]]),np.array([4,5]),np.array([6,7])
    y=np.array([[2,3],[1,1]])
    _,g=objective(w,mode,batch,y,cfg)
    peak=0.
    for name,z in g.items():
        pos=np.unravel_index(np.argmax(abs(z)),z.shape)
        old=w[name][pos]
        a=[]
        for sign in (1,-1):
            w[name][pos]=old+sign*1e-6
            a.append(objective(w,mode,batch,y,cfg)[0])
        w[name][pos]=old
        e=abs((a[0]-a[1])/2e-6-z[pos])/max(1.,abs(z[pos]))
        peak=max(peak,float(e))
    assert peak<1e-5
    return peak

def evaluate(mode,w,c,rows):
    pred=[]
    for i in range(0,len(rows),32):
        part=[r[:2] for r in rows[i:i+32]]
        out=objective(w,mode,inputs(c,part))
        pred.extend(extract(t,*a) for (t,_),a in zip(part,out))
    ok=[norm(z)==norm(r[2]) for z,r in zip(pred,rows)]
    names=[b for b,r in zip(ok,rows) if r[2] not in (UNKNOWN,CONFLICT)]
    oracle=sum(extract(t,*address(t,a))==a and len(a)<=10 for t,q,a in rows)
    return pred,dict(n=len(ok),em=sum(ok)/len(ok),concrete_n=len(names),
                     concrete_em=sum(names)/len(names),oracle_hits=oracle,distinct=len(set(pred)))

def run(mode,seed=11):
    stem=f"pointer-{mode}"+(f"-{seed}" if seed!=11 else "")
    error=check(mode)
    c=prepare('char')
    rng=random.Random(227)
    all_rows=list(examples('scenes-train'))
    training=rng.sample(all_rows,8192)
    rows=[(r['text'],r['q'],r['refs'][0]) for r in training]
    batches=[]
    for j in range(0,len(rows),512):
        part=sorted(rows[j:j+512],key=lambda r:len(r[0])+len(r[1]))
        batches.extend(part[i:i+64] for i in range(0,len(part),64))
    rng.shuffle(batches)
    w=model(mode,seed=seed)
    m,v=[{k:np.zeros_like(p) for k,p in w.items()} for _ in range(2)]
    loss=0.
    for step,b in enumerate(batches,1):
        x=inputs(c,[(t,q) for t,q,a in b])
        y=np.array([address(t,a) for t,q,a in b])
        z,g=objective(w,mode,x,y)
        loss+=z/y.size
        adam(w,m,v,g,y.size,step,lr_at(step,len(batches),.0008))
        del g
        if step%16==0:
            print(mode,step,loss/16,flush=True)
            loss=0.
    save(RUN/(stem+'.npz'),w)
    fresh=[(r['text'],q,a) for r in cases('train',128,331) for q,a in r['qa']]
    items=list(examples('scenes-tune'))
    held=[(r['text'],r['q'],r['refs'][0]) for r in items]
    report=dict(mode=mode,max_gradient_error=error,parameters=sum(t.size for t in w.values()),
        train_probe=evaluate(mode,w,c,rows[:512])[1],same_style=evaluate(mode,w,c,fresh)[1])
    pred,report['tune']=evaluate(mode,w,c,held)
    report['metrics']=score(items,{r['id']:a for r,a in zip(items,pred)},boot=5000)
    write(RUN/(stem+'.json'),report)
    print(mode,report['tune'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['read','attention'])
    p.add_argument("--seed",type=int,choices=[11,23,47],default=11)
    args=p.parse_args()
    run(args.mode,args.seed)
