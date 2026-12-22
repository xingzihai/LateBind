"""Reference decoding. Greedy choice marginalizes over all partial segment paths."""
from collections import defaultdict
import numpy as np
from net import CFG,norm,linear,recurrent,masks,sigmoid,encode
from mixture import softmax
from tokenizer import BOS,CTX,TURN,Q,A,END
from shortcuts import UNKNOWN,CONFLICT
from decode import load
from extra_cells import ExtraCell

def prefix(codec,t,q):
    x=codec.encode(t)
    if len(x)!=len(t): raise ValueError('context must have one token per character')
    ids=[BOS,CTX,TURN]+x+[Q]+codec.encode(q)+[A]
    if len(ids)>495: raise ValueError('input too long')
    return ids

def prepare_inputs(c,prompts):
    seqs=[prefix(c,t,q) for t,q in prompts]
    B=len(seqs)
    ids=np.zeros((B,max(map(len,seqs))),np.int32)
    for i,s in enumerate(seqs): ids[i,:len(s)]=s
    return ids,np.array(list(map(len,seqs))),np.array([len(t) for t,q in prompts])

class Recurrent:
    def __init__(self,w,mode,batch):
        if mode not in ('post','read'): raise ValueError(mode)
        self.w,self.mode=w,mode
        self.state=np.zeros((CFG['layers'],batch,CFG['width']),np.float32)

    def ingest(self,ids,lens=None):
        # Vectorized prompt path; a width-one call is the bounded streaming path.
        w=self.w
        h=w['E'][ids]
        rows=np.arange(len(h))
        if lens is None: lens=np.full(len(h),ids.shape[1])
        for layer,bank in enumerate(self.state):
            j=str(layer)
            z=linear(norm(h,w[j+'a'])[0],w[j+'W'])
            a,b,v=np.split(z,3,axis=2)
            a=sigmoid(a)
            states=(1-a)*np.tanh(v)
            states[:,0]+=a[:,0]*bank
            for i in range(1,h.shape[1]): states[:,i]+=a[:,i]*states[:,i-1]
            old=states if self.mode=='post' else np.concatenate([bank[:,None],states[:,:-1]],1)
            h=h+linear(sigmoid(b)*old,w[j+'O'])
            bank[:]=states[rows,lens-1]
            z,v=np.split(linear(norm(h,w[j+'b'])[0],w[j+'G']),2,-1)
            h=h+linear(z*sigmoid(z)*v,w[j+'R'])
        return norm(h,w['final'])[0]

def extract(w,mode,ids,lens,lengths):
    h=encode(w,mode,ids,np.zeros_like(ids))[0]
    B,T,D=h.shape
    q=(h[np.arange(B),lens-1]@w['H']).reshape(B,2,D)
    ix=np.arange(T)
    keys=h[:,np.minimum(ix+(ix>=3),T-1)]
    score=(q@keys.swapaxes(1,2))*D**-.5
    selected=[]
    for (s,e),l in zip(score,lengths):
        i,j=np.triu_indices(l)
        ok=(j-i)<16
        a,b=np.r_[0,1,2,i[ok]+3],np.r_[0,1,2,j[ok]+3]
        k=np.argmax(s[a]+e[b])
        selected.append((a[k],b[k]))
    return selected

def propose(w,h,keys,payload,head):
    p,u=np.split(h@w['H'],2,-1)
    a=sigmoid(u)
    z=h+np.tanh(p)*a
    pg=softmax(z@w['E'].T)
    if head=='generate' or not keys.shape[1]:
        return pg,None,np.ones(len(h))
    L=payload.shape[2]
    start=(keys@u[:,:,None])*h.shape[-1]**-.5
    logits=start+u[:,None,1:L+1]
    legal=payload>0
    nonempty=legal.any(axis=(1,2))
    logits=np.where(legal,logits,-np.inf)
    logits[~nonempty]=0.
    pc=softmax(logits.reshape(len(h),-1)).reshape(logits.shape)
    gate=np.where(nonempty,a[:,0],1.)
    return pg*gate[:,None],pc*(1-gate[:,None,None]),gate

class Marginal:
    """Conditional mass at a segment boundary and within unfinished copied strings."""
    def __init__(self,batch):
        self.ready=np.ones(batch)
        self.pending=[{} for _ in range(batch)]

    def advance(self,pg,pc,payload,forced=None):
        dist=pg.astype('d')*self.ready[:,None]
        if pc is not None:
            for i,p in enumerate(pc):
                np.add.at(dist[i],payload[i,:,0],p.sum(1)*self.ready[i])
        for i,unfinished in enumerate(self.pending):
            for k,mass in unfinished.items(): dist[i,k[0]]+=mass
        if not np.allclose(dist.sum(1),1,atol=1e-5):
            raise ArithmeticError('next-symbol distribution is not normalized')
        chosen=dist.argmax(1) if forced is None else np.asarray(forced)
        for i,x in enumerate(chosen):
            rest=defaultdict(float)
            z=dist[i,x]
            boundary=self.ready[i]*pg[i,x]
            if pc is not None:
                for j in np.flatnonzero(payload[i,:,0]==x):
                    boundary+=self.ready[i]*pc[i,j,0]
                    for l in range(1,pc.shape[2]):
                        if pc[i,j,l]:
                            rest[tuple(payload[i,j,1:l+1])]+=self.ready[i]*pc[i,j,l]/z
            for k,mass in self.pending[i].items():
                if k[0]!=x: continue
                if len(k)==1: boundary+=mass
                else: rest[k[1:]]+=mass/z
            self.ready[i]=boundary/z
            self.pending[i]=dict(rest)
        return chosen,dist

def greedy(w,cell,query,keys,payload,head,limit=17):
    b=len(query)
    beam=Marginal(b)
    tokens=[[] for _ in range(b)]
    stopped=np.zeros(b,bool)
    gates=[]
    for j in range(limit):
        pg,pc,gate=propose(w,query,keys,payload,head)
        ids,_=beam.advance(pg,pc,payload)
        gates.extend(gate[~stopped].tolist())
        for i,x in enumerate(ids):
            if x<8: stopped[i]=True
            if not stopped[i]: tokens[i].append(int(x))
        if stopped.all() or j+1==limit: break
        query=cell.ingest(ids[:,None])[:,0]
    return tokens,gates

def complete(ids,lens,h,L):
    n=int(lens.max())
    p=np.zeros((len(lens),n,L),np.int32)
    for k in range(L):
        p[:,:,k]=np.where(np.arange(n)+k<lens[:,None],ids[:,np.minimum(np.arange(n)+3+k,ids.shape[1]-1)],0)
    return h[:,3:3+n].copy(),p

def answer(w,mode,head,c,prompts,limit=17):
    ids,lens,lengths=prepare_inputs(c,prompts)
    if head=='extract':
        choices=extract(w,mode,ids,lens,lengths)
        return [([UNKNOWN,CONFLICT,''][i] if i<3 else t[i-3:j-2]) for (t,_),(i,j) in zip(prompts,choices)],[]
    cell=(Recurrent if mode in ("read","post") else ExtraCell)(w,mode,len(prompts))
    h=cell.ingest(ids,lens)
    z=h[np.arange(len(h)),lens-1]
    keys,pay=complete(ids,lengths,h,4 if head=='span' else 1)
    tokens,gates=greedy(w,cell,z,keys,pay,head,limit)
    return [c.decode(x,False) for x in tokens],gates

if __name__=='__main__':
    from segmentation import prepare
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('weights',type=Path)
    p.add_argument('context')
    p.add_argument('question')
    args=p.parse_args()
    _,m,head,seed=args.weights.stem.split('-')
    print(answer(load(args.weights),m,head,prepare('char'),[(args.context,args.question)])[0][0])
