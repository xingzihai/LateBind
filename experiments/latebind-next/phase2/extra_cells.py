"""Cache paths for additional matched backbone comparisons."""
import numpy as np
from net import CFG,norm,linear,sigmoid,masks,attend

class ExtraCell:
    def __init__(self,w,mode,batch):
        self.w,self.mode=w,mode
        self.batch=batch
        self.banks=[None]*CFG['layers']
        self.ready=False

    def ingest(self,ids,lens=None):
        w=self.w
        B,T=ids.shape
        if lens is None: lens=np.full(B,T)
        if self.ready: assert T==1
        h=w['E'][ids]
        if self.mode=='attention':
            if not self.ready:
                self.lens=lens.copy()
                self.valid=np.arange(T)[None,:]<lens[:,None]
                mask=masks(np.zeros_like(ids),[],h.dtype)
            else:
                self.valid=np.column_stack((self.valid,np.ones(B,bool)))
        for i,bank in enumerate(self.banks):
            j=str(i)
            raw=linear(norm(h,w[j+'a'])[0],w[j+'W'])
            if self.mode=='attention':
                if not self.ready:
                    y,(_,k,v,_)=attend(raw,mask,CFG['heads'])
                    self.banks[i]=(k.copy(),v.copy())
                else:
                    q,k,v=raw.reshape(B,1,3,CFG['heads'],-1).transpose(2,0,3,1,4)
                    d=q.shape[-1]
                    angle=self.lens[:,None,None,None]*10000.**(-np.arange(0,d,2)/d)
                    co,si=np.cos(angle).astype('f'),np.sin(angle).astype('f')
                    def rot(z):
                        a,b=z[...,0::2],z[...,1::2]
                        return np.stack((a*co-b*si,a*si+b*co),axis=-1).reshape(z.shape)
                    keys=np.concatenate((bank[0],rot(k)),2)
                    vals=np.concatenate((bank[1],v),2)
                    self.banks[i]=keys,vals
                    s=(rot(q)@keys.swapaxes(-1,-2))*d**-.5
                    s=np.where(self.valid[:,None,None,:],s,-np.inf)
                    p=np.exp(s-s.max(-1,keepdims=True))
                    y=((p/p.sum(-1,keepdims=True))@vals).reshape(B,1,-1)
            else:
                a,b,v=np.split(raw,3,-1)
                a=sigmoid(a)
                parts=[]
                new=[]
                lags=CFG['models']['multi']
                for n,(lag,alpha,z) in enumerate(zip(lags,np.split(a,len(lags),-1),np.split((1-a)*np.tanh(v),len(lags),-1))):
                    cache=np.zeros((B,lag+T,z.shape[-1]),dtype=h.dtype)
                    if bank is not None: cache[:,:lag]=bank[n]
                    for t in range(0,T,lag):
                        count=min(lag,T-t)
                        cache[:,lag+t:lag+t+count]=z[:,t:t+count]+alpha[:,t:t+count]*cache[:,t:t+count]
                    parts.append(cache[:,:T])
                    new.append(cache[np.arange(B)[:,None],lens[:,None]+np.arange(lag)])
                self.banks[i]=new
                y=sigmoid(b)*np.concatenate(parts,-1)
            h=h+linear(y,w[j+'O'])
            z,v=np.split(linear(norm(h,w[j+'b'])[0],w[j+'G']),2,-1)
            h=h+linear(z*sigmoid(z)*v,w[j+'R'])
        if self.mode=='attention' and self.ready: self.lens+=1
        self.ready=True
        return norm(h,w['final'])[0]
