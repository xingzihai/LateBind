"""Bounded streaming copy memory. No source text or full history is needed after admission."""
import numpy as np,time,json
from shortcuts import OUT,REPORT
from common import read,write,digest
from pilot import save
from inference import *
from segmentation import prepare

class Slots:
    def __init__(self,capacity,width=256,L=4,policy='fifo',precision='float32',router=None,retention=.985):
        if not 0.<=retention<=1.: raise ValueError(retention)
        self.retention=retention
        self.K,self.L,self.policy,self.router=capacity,L,policy,router
        if policy=='learned' and router is None: raise ValueError('router required')
        self.keys=np.zeros((capacity,width),dtype=precision)
        self.bytes=np.zeros((capacity,L),np.uint16)
        self.starts=np.full(capacity,-1,np.int32)
        self.priority=np.zeros(capacity,np.float32)
        self.scale=np.ones(capacity,np.float32) if precision=='int8' else None
        self.counts=np.zeros(4,dtype=np.int64) # offers, accepted, hits merged, replacements
        self.clock=0
    def sizes(self):
        return dict(address=self.keys.nbytes+(0 if self.scale is None else self.scale.nbytes),
            content=self.bytes.nbytes,index=self.starts.nbytes,control=self.priority.nbytes+8,
            router=0 if self.router is None else self.router.nbytes)
    def readout(self):
        v=self.keys.astype(np.float32)
        if self.scale is not None: v*=self.scale[:,None]
        return v,self.bytes.copy()
    def add(self,hidden,token):
        i=self.clock
        self.clock+=1
        self.counts[0]+=1
        if not self.K: return
        # Continuation characters arrive after the address was admitted.
        age=i-self.starts
        if self.L>1:
            live=np.where((self.starts>=0)&(age<self.L))[0]
            self.bytes[live,age[live]]=token
            if self.policy=='learned':
                # Merge only complete identical payloads; never retain a stale suffix.
                for k in live[age[live]==self.L-1]:
                    matches=np.where((age>=self.L)&np.all(self.bytes==self.bytes[k],axis=1))[0]
                    if len(matches):
                        self.priority[k]=max(self.priority[k],self.priority[matches].max())
                        self.counts[2]+=len(matches)
                        self.starts[matches]=-1
                        self.bytes[matches]=0
                        self.priority[matches]=0
        if self.policy=='fifo':
            j=i%self.K
            priority=1.
        else:
            self.priority*=self.retention
            priority=float(1/(1+np.exp(-np.clip(hidden@self.router[:-1]+self.router[-1],-16,16))))
            if self.L==1 and np.any(self.bytes[:,0]==token):
                j=int(np.argmax(self.bytes[:,0]==token))
                self.counts[2]+=1
                priority=max(priority,self.priority[j])
            else:
                j=int(np.argmin(self.priority))
                if self.starts[j]!=-1 and self.priority[j]>priority: return
        self.counts[3]+=int(self.starts[j]>=0)
        self.counts[1]+=1
        self.starts[j]=i
        self.priority[j]=priority
        self.bytes[j].fill(0)
        self.bytes[j,0]=token
        if self.scale is None: self.keys[j]=hidden
        else:
            self.scale[j]=max(np.max(abs(hidden)),1e-8)/127
            self.keys[j]=np.rint(hidden/self.scale[j]).clip(-127,127)

def stream(w,mode,head,codec,context,question,slots):
    """Pass context as an iterator of token IDs. No full prefix allocation."""
    cell=Recurrent(w,mode,1)
    def consume(x): return cell.ingest(np.array([[x]],np.int32))[0,0]
    for x in (BOS,CTX,TURN): consume(x)
    for x in context: slots.add(consume(x),x)
    for x in [Q]+codec.encode(question)+[A]: z=consume(x)
    k,p=slots.readout()
    ids,g=greedy(w,cell,z[None],k[None],p[None],head)
    return codec.decode(ids[0],False),g

def train_router(mode,head,seed=11):
    """Linear admission logit, trained on copyable characters of training rows only."""
    name=f'mix-{mode}-{head}-{seed}'
    path=OUT/(name+'.npz')
    w=load(path)
    codec=prepare('char')
    data=list(read(OUT/'train.jsonl'))
    rng=np.random.default_rng(913)
    idx=rng.choice(len(data),2048,replace=False)
    rows=sorted([data[j] for j in idx],key=lambda r:len(r['text']))
    features=[]
    targets=[]
    for i in range(0,len(rows),32):
        part=rows[i:i+32]
        x,lens,n=prepare_inputs(codec,[(r['text'],'') for r in part])
        h=Recurrent(w,mode,len(x)).ingest(x,lens)
        for j,r in enumerate(part):
            features.append(h[j,3:3+n[j]].copy())
            targets.extend(float(k in r['a']) for k in r['text'])
    X=np.concatenate(features)
    X=np.column_stack((X,np.ones(len(X),dtype='f')))
    y=np.asarray(targets,dtype='f')
    theta=np.zeros(X.shape[1],dtype='f')
    m=theta.copy()
    v=theta.copy()
    step=0
    for _ in range(3):
        perm=rng.permutation(len(y))
        for j in range(0,len(y),512):
            i=perm[j:j+512]
            step+=1
            pred=sigmoid(X[i]@theta)
            grad=X[i].T@(pred-y[i])/len(i)+.001*theta
            m=.9*m+.1*grad
            v=.98*v+.02*grad**2
            theta-=.004*m/(1-.9**step)/(np.sqrt(v/(1-.98**step))+1e-8)
    dest=OUT/(name+'-router.npz')
    save(dest,dict(theta=theta))
    meta=dict(model=digest(path),weights=digest(dest),parameters=int(theta.size),rows=len(rows),
        labels=len(y),positive=int(y.sum()),optimizer_steps=step,epochs=3)
    write(REPORT/(name+'-router.json'),meta)
    return theta

def check():
    from mixture import init_model
    c=prepare('char')
    w=init_model('read',11)
    seq=c.encode('山川和长江之间有一座桥。')
    ids,l,n=prepare_inputs(c,[(c.decode(seq),'在哪里？')])
    h=Recurrent(w,'read',1).ingest(ids,l)
    for L in (1,4):
        ref,pay=complete(ids,n,h,L)
        s=Slots(len(seq),L=L)
        for j,x in enumerate(seq): s.add(h[0,3+j],x)
        x,y=s.readout()
        assert np.array_equal(x,ref[0]) and np.array_equal(y,pay[0])
        for prec in ['float32','float16','int8']:
            s=Slots(8,L=L,precision=prec,policy='learned',router=np.zeros(257,dtype='f'))
            sizes=s.sizes()
            for i,x in enumerate(seq*50): s.add(h[0,3+i%len(seq)],x)
            assert s.sizes()==sizes
            for pos,k in zip(s.starts,s.bytes):
                if pos>=0: assert np.array_equal(k[k>0],(seq*50)[pos:pos+L])
            assert np.isfinite(s.readout()[0]).all()
    print('bounded slot checks passed')

if __name__=='__main__': check()
