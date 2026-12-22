"""Exact semi-Markov training. Each target is an observed string, not an action trace."""
import numpy as np
from net import init,CFG,encode,linear,outer,norm_grad,attend_grad,recurrent_grad,sigmoid
from composition import encode_row,UNKNOWN,CONFLICT
from tokenizer import END

HEADS=('generate','extract','token','span')
def init_model(mode,seed,cfg=CFG,dtype=np.float32):
    w=init(mode,seed,cfg,dtype)
    d=cfg['width']
    w['H']=np.random.default_rng(111+seed).normal(0,.02,size=(d,2*d)).astype(dtype)
    return w

def pack(c,rows,head):
    seqs=[]
    for r in rows:
        x,y,n=encode_row(c,r)
        seqs.append((x,y,n))
    B=len(rows)
    M=max(len(x)+(0 if head=='extract' else len(y)-1) for x,y,n in seqs)
    J=max(len(y) for x,y,n in seqs)
    ids=np.zeros((B,M),np.int32)
    ys=np.zeros((B,J),np.int32)
    pos=np.zeros((B,J),np.int32)
    loc=np.zeros((B,3),np.int32)
    matches=[]
    for i,((x,y,n),r) in enumerate(zip(seqs,rows)):
        seq=x if head=='extract' else x+y[:-1]
        ids[i,:len(seq)]=seq
        ys[i,:len(y)]=y
        pos[i,:len(y)]=len(x)-1+np.arange(len(y))
        loc[i]=[n,len(y),len(seq)]
        if head=='extract':
            a=r['a']
            text=r['text']
            if a in (UNKNOWN,CONFLICT):
                k=int(a==CONFLICT)
                pairs=[(k,k)]
            else:
                pairs=[(j+3,j+len(a)+2) for j in range(n) if text.startswith(a,j)] or [(2,2)]
            matches.append(pairs)
    return ids,ys,pos,loc,matches

def softmax(z,axis=-1):
    p=np.exp(z-z.max(axis,keepdims=True))
    return p/p.sum(axis,keepdims=True)

def latent(mass,ns):
    """Forward-backward on answer boundaries. mass[b,t,l-1] consumes l symbols."""
    B,J,L=mass.shape
    f=np.zeros((B,J+L),np.float64)
    b=np.zeros_like(f)
    rows=np.arange(B)
    f[:,0]=1.
    for t in range(J): f[:,t+1:t+1+L]+=f[:,t,None]*mass[:,t]
    b[rows,ns]=1.
    for t in reversed(range(J)): b[:,t]+=(mass[:,t]*b[:,t+1:t+1+L]).sum(1)
    prob=f[rows,ns]
    if not np.all(np.isfinite(prob)&(prob>0)): raise FloatingPointError('invalid string mass')
    assert np.allclose(prob,b[:,0],rtol=1e-8,atol=0.)
    adj=np.stack([b[:,l:l+J] for l in range(1,L+1)],-1)
    return -np.log(prob).sum(),(f[:,:J,None]*adj)/prob[:,None,None]

def head_loss(w,h,batch,head):
    ids,ys,pos,loc,matches=batch
    B,T,D=h.shape
    lengths,ns,_=loc.T
    R=np.arange(B)
    g=np.zeros_like(h)
    grad={'E':np.zeros_like(w['E'])}
    if head=='extract':
        query=h[R,pos[:,0]]
        u=(query@w['H']).reshape(B,2,D)
        ix=np.arange(T)
        addr=np.minimum(ix+(ix>=3),T-1)
        keys=h[:,addr]
        score=(u@keys.swapaxes(1,2))*D**-.5
        p=softmax(np.where(ix[None,None,:]<(lengths+3)[:,None,None],score,-np.inf))
        loss=0.
        dl=p.copy()
        for i,pairs in enumerate(matches):
            a,b=np.array(pairs).T
            mass=p[i,0,a].astype('d')*p[i,1,b]
            loss-=np.log(mass.sum())
            resp=mass/mass.sum()
            np.add.at(dl[i,0],a,-resp)
            np.add.at(dl[i,1],b,-resp)
        dl*=D**-.5
        dq=(dl@keys).reshape(B,-1)
        grad['H']=query.T@dq
        g[:,addr[:-1]]=dl.swapaxes(1,2)[:,:-1]@u
        g[R,pos[:,0]]+=dq@w['H'].T
        return loss,2*B,g,grad
    # Only compute the lexical softmax at supervised states.
    J=ys.shape[1]
    bi,ti=np.where(np.arange(J)[None,:]<ns[:,None])
    q=h[bi,pos[bi,ti]]
    p0,u=np.split(q@w['H'],2,-1)
    v=np.tanh(p0)
    a=sigmoid(u)
    z=q+v*a
    lex=softmax(z@w['E'].T)
    y=ys[bi,ti]
    rr=np.arange(len(y))
    py=lex[rr,y].astype('d')
    du=np.zeros_like(u)
    if head=='generate':
        loss=-np.log(py).sum()
        wg=np.ones_like(py)
    else:
        L=4 if head=='span' else 1
        N=int(max(lengths))
        source=ids[:,3:3+N]
        keys=h[:,3:3+N]
        queries=np.zeros((B,J,D),h.dtype)
        queries[bi,ti]=u
        scores=(queries@keys.swapaxes(1,2))*D**-.5
        # Global normalization over all legal (start,length) pairs.
        gate=a[:,0].astype('d')
        starts=np.arange(N)
        scores=scores[bi,ti,:,None]+u[:,None,1:L+1]
        legal=starts[None,:,None]+np.arange(L)<lengths[bi,None,None]
        prob=softmax(np.where(legal,scores,-np.inf).reshape(len(y),-1)).reshape(scores.shape)
        hits=np.ones_like(prob,dtype=bool)
        for k in range(L):
            match=(source[bi[:,None],np.minimum(starts+k,N-1)]==
                   ys[bi,np.minimum(ti+k,J-1),None])&(ti+k<ns[bi])[:,None]
            hits[:,:,k: ]&=match[:,:,None]
        mass=np.zeros((B,J,L),np.float64)
        mass[bi,ti]=(1-gate[:,None])*(prob*hits).sum(1,dtype='d')
        mass[bi,ti,0]+=gate*py
        loss,adj=latent(mass,ns)
        adj=adj[bi,ti]
        wg=adj[:,0]*gate*py
        posterior=prob*hits*((1-gate[:,None,None])*adj[:,None,:])
        wc=posterior.sum((1,2))
        du[:,0]=(wg+wc)*gate-wg
        dscore=(prob*wc[:,None,None]-posterior).astype(h.dtype)
        du[:,1:L+1]+=dscore.sum(1)
        ds=np.zeros((B,J,N),dtype=h.dtype)
        ds[bi,ti]=dscore.sum(2)*D**-.5
        du+=(ds@keys)[bi,ti]
        g[:,3:3+N]+=ds.swapaxes(1,2)@queries
    lex[rr,y]-=1.
    lex*=wg[:,None]
    grad['E']=lex.T@z
    dz=lex@w['E']
    dp=dz*a*(1-v*v)
    du+=dz*v*a*(1-a)
    proj=np.concatenate((dp,du),1)
    grad['H']=q.T@proj
    g[bi,pos[bi,ti]]+=dz+proj@w['H'].T
    return loss,len(y),g,grad

def objective(w,mode,batch,head,cfg=CFG,back=True):
    x=batch[0]
    h,(last,layers)=encode(w,mode,x,np.zeros_like(x),cfg,back)
    loss,n,g,grad=head_loss(w,h,batch,head)
    if not back: return loss,n
    g,grad['final']=norm_grad(last,g)
    for i in reversed(range(len(layers))):
        j=str(i)
        a,ca,cm,ym,u,cb,z,v,gate,r=layers.pop()
        grad[j+'R']=outer(r,g)
        dr=linear(g,w[j+'R'].T)
        dz=dr*v*gate*(1+z*(1-gate))
        dv=dr*z*gate
        gw=np.concatenate([dz,dv],-1)
        grad[j+'G']=outer(u,gw)
        gu,grad[j+'b']=norm_grad(cb,linear(gw,w[j+'G'].T))
        g+=gu
        grad[j+'O']=outer(ym,g)
        dy=linear(g,w[j+'O'].T)
        ds=attend_grad(cm,dy) if mode=='attention' else recurrent_grad(cm,dy)
        grad[j+'W']=outer(a,ds)
        gn,grad[j+'a']=norm_grad(ca,linear(ds,w[j+'W'].T))
        g+=gn
    np.add.at(grad['E'],x,g)
    return loss,n,grad
