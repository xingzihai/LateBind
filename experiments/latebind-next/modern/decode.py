"""Batched inference with document-safe prefill and a separate incremental path."""
import json
from pathlib import Path
import numpy as np
from common import RUN, digest
from net import CFG, masks, attend, recurrent, norm, sigmoid, linear, rotate
from tokenizer import Codec,BOS,EOS,CTX,Q,A,END,BYTE

def choose(mode):
    candidates=[]
    for rate in ['3e-04','8e-04']:
        path=RUN/(mode+'-'+rate)
        info=json.loads((path/'settings.json').read_text())
        hist=json.loads((path/'history.json').read_text())
        if len(hist)!=128 or info['config']!=CFG:
            raise ValueError('selection requires both complete 128-step runs')
        if digest(RUN/'vocab.json')!=info['fingerprints']['vocab.json']:
            raise ValueError('vocab changed')
        for item in hist:
            if 'validation' in item:
                candidates.append((item['validation']['loss'],info['peak'],item['step'],path))
    score,lr,step,path=min(candidates)
    return path/'best.npz',dict(mode=mode,lr=lr,step=step,selection_loss=score)

def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].astype('f') for k in z.files}

def mix(w,j,h,y):
    h=h+linear(y,w[j+'O'])
    z,v=np.split(linear(norm(h,w[j+'b'])[0],w[j+'G']),2,-1)
    return h+linear(z*sigmoid(z)*v,w[j+'R'])

class Cache:
    """One batch. Left pad is a different document. Keys use the same relative RoPE offset."""
    def __init__(self,w,mode,prompts):
        self.w,self.mode=w,mode
        self.lags=CFG['models'][mode]
        self.B=len(prompts)
        self.pos=max(map(len,prompts))
        self.starts=self.pos-np.array(list(map(len,prompts)))
        self.state=[]
        B,T,D=self.B,self.pos,CFG['width']
        x=np.zeros((B,T),np.int32)
        for i,p in enumerate(prompts):
            assert len(p)>0
            x[i,-len(p):]=p
        doc=(np.arange(T)[None,:]>=self.starts[:,None]).astype(np.int32)
        mask=masks(doc,self.lags,w['E'].dtype)
        h=w['E'][x]
        for i in range(CFG['layers']):
            j=str(i)
            raw=linear(norm(h,w[j+'a'])[0],w[j+'W'])
            if mode=='attention':
                y,(_,k,v,_)=attend(raw,mask,CFG['heads'])
                self.state.append((k.copy(),v.copy()))
            else:
                y,c=recurrent(raw,mask,mode=='post')
                saved=[]
                for lag,arr in zip(self.lags,np.split(c[3],len(self.lags),axis=2)):
                    count=min(lag,T)
                    bank=np.zeros((B,lag,arr.shape[2]),dtype=arr.dtype)
                    bank[:,-count:]=arr[:,-count:]*doc[:,-count:,None]
                    saved.append(bank)
                self.state.append(saved)
            h=mix(w,j,h,y)
        self.logits=norm(h[:,-1],w['final'])[0]@w['E'].T

    def reserve_attention(self,capacity):
        """Optional fixed allocation for benchmarking and streaming without KV copies."""
        if self.mode!='attention' or capacity<self.pos:
            raise ValueError('need attention and sufficient capacity')
        def reserve(a):
            z=np.empty((*a.shape[:2],capacity,a.shape[-1]),dtype=a.dtype)
            z[:,:,:self.pos]=a
            return z
        self.buffers=[(reserve(k),reserve(v)) for k,v in self.state]
        self.state=[(k[:,:,:self.pos],v[:,:,:self.pos]) for k,v in self.buffers]

    def step(self,ids):
        B,w=self.B,self.w
        h=w['E'][np.asarray(ids)][:,None,:]
        for i,cache in enumerate(self.state):
            j=str(i)
            raw=linear(norm(h,w[j+'a'])[0],w[j+'W'])
            if self.mode=='attention':
                heads=CFG['heads']
                q,k,v=raw.reshape(B,1,3,heads,-1).transpose(2,0,3,1,4)
                d=q.shape[-1]
                angle=self.pos*10000.**(-np.arange(0,d,2)/d)
                co,si=np.cos(angle).astype('f'),np.sin(angle).astype('f')
                def rope(a):
                    u,z=a[...,0::2],a[...,1::2]
                    return np.stack((u*co-z*si,u*si+z*co),axis=-1).reshape(a.shape)
                if hasattr(self,'buffers'):
                    keys,vals=self.buffers[i]
                    if self.pos>=keys.shape[2]: raise ValueError('KV capacity reached')
                    keys[:,:,self.pos:self.pos+1]=rope(k)
                    vals[:,:,self.pos:self.pos+1]=v
                    keys,vals=keys[:,:,:self.pos+1],vals[:,:,:self.pos+1]
                else:
                    keys=np.concatenate((cache[0],rope(k)),axis=2)
                    vals=np.concatenate((cache[1],v),axis=2)
                self.state[i]=(keys,vals)
                score=(rope(q)@keys.swapaxes(-1,-2))*(d**-.5)
                score+=np.where(np.arange(self.pos+1)<self.starts[:,None],-np.inf,0)[:,None,None,:]
                att=np.exp(score-score.max(-1,keepdims=True))
                y=((att/att.sum(-1,keepdims=True))@vals).reshape(B,1,-1)
            else:
                a,b,v=np.split(raw,3,-1)
                p=np.concatenate([bank[:,:1] for bank in cache],axis=2)
                a=sigmoid(a)
                new=a*p+(1-a)*np.tanh(v)
                y=sigmoid(b)*(new if self.mode=='post' else p)
                for bank,z in zip(cache,np.split(new,len(cache),axis=2)):
                    bank[:,:-1]=bank[:,1:]
                    bank[:,-1:]=z
            h=mix(w,j,h,y)
        self.logits=norm(h[:,0],w['final'])[0]@w['E'].T
        self.pos+=1
        return self.logits

def prompt(codec,context,question,limit=32):
    q=codec.encode(question)
    t=codec.encode(context)
    n=CFG['context']-len(q)-limit-4
    if n<0: raise ValueError('question exceeds context')
    n=min(n,len(t))
    while n<len(t) and n>0 and BYTE+128<=t[n]<BYTE+192: n-=1
    return [BOS,CTX]+t[:n]+[Q]+q+[A],codec.decode(t[:n])

def generate(w,mode,codec,prompts,limit=32):
    cache=Cache(w,mode,prompts)
    out=[[] for _ in prompts]
    done=set()
    for t in range(limit):
        choice=cache.logits.argmax(-1)
        for i,x in enumerate(choice):
            if i in done: continue
            if x<BYTE: done.add(i)
            else: out[i].append(int(x))
        if len(done)==len(prompts) or t+1==limit: break
        cache.step(choice)
    return [codec.decode(ids,False) for ids in out]

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=CFG['models'])
    a.add_argument('context')
    a.add_argument('question')
    a.add_argument('--weights',type=Path)
    args=a.parse_args()
    codec=Codec.load()
    path=args.weights or choose(args.mode)[0]
    seq,view=prompt(codec,args.context,args.question)
    if view!=args.context: print('Warning: passage truncated')
    print(generate(load(path),args.mode,codec,[seq])[0])
