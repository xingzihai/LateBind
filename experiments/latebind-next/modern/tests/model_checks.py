from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from net import *
from common import RUN
from tokenizer import BOS

def stream(w,mode,x,doc,cfg):
    # Deliberately sequential, no scan/mask reuse. Independent cache per layer.
    D=cfg['width']
    H=cfg['heads']
    step=[]
    def rms(q,s): return (q/np.sqrt((q*q).mean()+1e-6))*s
    for t,id in enumerate(x):
        if t==0 or doc[t]!=doc[t-1]:
            state=[[] for _ in range(cfg['layers'])]
            pos=0
        y=w['E'][id]
        for i,history in enumerate(state):
            k=str(i)
            u=rms(y,w[k+'a'])@w[k+'W']
            if mode=='attention':
                q,key,v=u.reshape(3,H,D//H)
                def rope(tensor):
                    a=pos*10000**(-np.arange(0,D//H,2)/(D//H))
                    z=tensor[:,::2]+1j*tensor[:,1::2]
                    r=z*np.exp(1j*a)
                    return np.stack([r.real,r.imag],axis=-1).reshape(H,-1)
                history.append((rope(key),v))
                z,val=np.stack([np.stack(h) for h in history]).transpose(1,0,2,3)
                prob=(z*rope(q)).sum(-1)/np.sqrt(D//H)
                prob=np.exp(prob-prob.max(0))
                out=(val*(prob/prob.sum(0))[:,:,None]).sum(0).ravel()
            else:
                lag=cfg['models'][mode]
                n=D//len(lag)
                prev=np.concatenate([history[-d][j*n:(j+1)*n] if d<=len(history)
                                     else np.zeros(n) for j,d in enumerate(lag)])
                a,b,v=np.split(u,3)
                h=prev*sigmoid(a)+sigmoid(-a)*np.tanh(v)
                out=sigmoid(b)*(h if mode=='post' else prev)
                history.append(h)
            y=y+out@w[k+'O']
            z,v=np.split(rms(y,w[k+'b'])@w[k+'G'],2)
            y=y+((z*sigmoid(z))*v)@w[k+'R']
        step.append(rms(y,w['final'])@w['E'].T)
        pos+=1
    return np.stack(step)

def checks():
    rng=np.random.default_rng(445)
    mini=dict(CFG,width=16,ff=24,layers=2,vocab=31)
    batch=rng.integers(0,31,(2,49,3),dtype=np.int32)
    batch[:,:,2]=0
    batch[:,40:,2]=1
    batch[:,::3,1]=-1
    results={}
    packed=np.load(RUN/'packed.npy',mmap_mode='r')
    assert packed.shape==(4096,512,3)
    assert (packed[:,0,0]==BOS).all()
    assert np.all((packed[:,1:,0]==BOS)==(np.diff(packed[:,:,2])!=0))
    for mode in CFG['models']:
        p=init(mode,11,mini,np.float64)
        loss,n,hits,g=objective(p,mode,batch,mini)
        errors=[]
        for k,v in p.items():
            for j in rng.choice(v.size,size=3,replace=False):
                orig=v.flat[j]
                v.flat[j]=orig+1e-5
                hi=objective(p,mode,batch,mini,False)[0]
                v.flat[j]=orig-1e-5
                lo=objective(p,mode,batch,mini,False)[0]
                v.flat[j]=orig
                errors.append(abs((hi-lo)/2e-5-g[k].flat[j])/max(1,abs(g[k].flat[j])))
        assert max(errors)<1e-5,(mode,max(errors))
        w=init(mode,11)
        assert sum(v.size for v in w.values())==6951168
        x,_,doc=packed[0,:64].T.copy()
        doc[:40]=0
        doc[40:]=1
        z=encode(w,mode,x[None],doc[None])[0][0]@w['E'].T
        ref=stream(w,mode,x,doc,CFG)
        gap=float(abs(z-ref).max())
        assert gap<1e-4,(mode,gap)
        xx=x.copy()
        xx[:40]=3
        other=encode(w,mode,xx[None],doc[None])[0][0]@w['E'].T
        assert np.allclose(z[40:],other[40:],atol=1e-5)
        prefix=encode(w,mode,x[None,:31],doc[None,:31])[0][0]@w['E'].T
        assert abs(prefix-z[:31]).max()<1e-4
        results[mode]=dict(derivatives=len(errors),max_gradient_error=float(max(errors)),max_logits_error=gap)
        print(mode,results[mode],flush=True)
    return results
if __name__=='__main__':
    from common import write
    write(RUN/'checks.json',checks())
