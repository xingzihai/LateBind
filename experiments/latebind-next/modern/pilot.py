"""Fixed-order 128-step pilot. Restart the same command to resume a run."""
import argparse, math, time, resource, os, json, sys
from pathlib import Path
import numpy as np
from common import RUN, ROOT, digest, write, key
from net import CFG, init, objective

def lr_at(step,steps,peak):
    warm=max(1,round(steps*.03))
    if step<=warm: return peak*step/warm
    return peak*(.55+.45*math.cos(math.pi*(step-warm)/(steps-warm)))

def adam(w,m,v,g,n,step,lr):
    for z in g.values(): z/=n
    norm=math.sqrt(sum(float(np.vdot(z,z)) for z in g.values()))
    if not math.isfinite(norm): raise FloatingPointError('invalid gradient')
    for k,p in w.items():
        u=g[k]
        if norm>1: u/=norm
        m[k]*=.9
        m[k]+=.1*u
        v[k]*=.95
        v[k]+=.05*u*u
        if p.ndim>1 and k!='E': p*=1-lr*.1
        p-=lr/(1-.9**step)*m[k]/(np.sqrt(v[k]/(1-.95**step))+1e-8)
    return norm

def update(w,mode,block,micro):
    loss=n=hits=0
    agg=None
    for j in range(0,len(block),micro):
        a,b,c,g=objective(w,mode,block[j:j+micro])
        loss+=a
        n+=b
        hits+=c
        if agg is None: agg=g
        else:
            for k,z in g.items(): agg[k]+=z
        del g
    return loss,n,hits,agg

def evaluate(w,mode,val,micro):
    a=b=c=0
    for j in range(0,len(val),micro):
        loss,n,hits=objective(w,mode,val[j:j+micro],back=False)
        a+=loss
        b+=n
        c+=hits
    return dict(loss=a/b,top1=c/b,labels=b)

def save(path,arrays):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,**arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def train(mode,peak,micro,stop):
    seed=11
    steps=CFG['pilot_tokens']//CFG['batch_tokens']
    size=CFG['batch_tokens']//CFG['context']
    code=Path(__file__).parent
    info=dict(mode=mode,peak=peak,micro=micro,steps=steps,seed=seed,config=CFG,
              fingerprints={p.name:digest(p) for p in [code/'net.py',code/'pilot.py',RUN/'packed.npy',
                                                       RUN/'validation.npy',RUN/'vocab.json']})
    job=RUN/f'{mode}-{peak:.0e}'
    job.mkdir(parents=True,exist_ok=True)
    w=init(mode,seed)
    m,v=[{k:np.zeros_like(p) for k,p in w.items()} for _ in range(2)]
    hist=[]
    last=job/'resume.npz'
    if last.exists():
        with np.load(last,allow_pickle=False) as z:
            if json.loads(str(z['info']))!=info: raise ValueError('configuration mismatch')
            hist=json.loads(str(z['history']))
            for kind,state in [('p',w),('m',m),('v',v)]:
                for k in state: state[k][...]=z[kind+k]
    packed=np.load(RUN/'packed.npy',mmap_mode='r')
    val=np.load(RUN/'validation.npy')
    assert len(packed)==steps*size
    assert sum(p.size for p in w.values())==6951168
    write(job/'settings.json',info)
    for step in range(len(hist)+1,min(stop,steps)+1):
        t=time.monotonic()
        loss,n,hits,g=update(w,mode,packed[(step-1)*size:step*size],micro)
        lr=lr_at(step,steps,peak)
        norm=adam(w,m,v,g,n,step,lr)
        del g
        elapsed=time.monotonic()-t
        item=dict(step=step,loss=loss/n,top1=hits/n,labels=n,lr=lr,grad_norm=norm,
                  train_seconds=elapsed,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if step%32==0:
            item['validation']=evaluate(w,mode,val,micro)
            if all(old['validation']['loss']>item['validation']['loss'] for old in hist if 'validation' in old):
                save(job/'best.npz',w)
        hist.append(item)
        if step%4==0 or step==stop or step==1:
            state={kind+k:p for kind,d in [('p',w),('m',m),('v',v)] for k,p in d.items()}
            save(last,dict(**state,info=json.dumps(info),history=json.dumps(hist)))
        write(job/'history.json',hist)
        print(json.dumps(item),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=CFG['models'])
    ap.add_argument('peak',type=float,choices=[.0003,.0008])
    ap.add_argument('--micro',type=int,default=2)
    ap.add_argument('--stop',type=int,default=128)
    args=ap.parse_args()
    if args.micro<1: ap.error('micro > 0')
    train(args.mode,args.peak,args.micro,args.stop)
