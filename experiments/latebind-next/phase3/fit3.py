"""Paired address training. Only the question/label map changes in A/B/C."""
import time,resource,sys,json,hashlib,random,os,shutil,argparse
from pathlib import Path
import numpy as np
from p3data import OUT,REP,DIR,get,train_rows,records,prepare,digest,key,write,ROOT
from address import model,inputs,address,objective,extract,adam,lr_at,CFG,save
CORE=['read-mean','multi-next','attention-next']
EXTRA=['read-next','multi-mean','attention-mean']
SEED=[11,23,47]
MAIN=[f'{m}-{a}-{s}-331' for s in SEED for m in CORE for a in 'AB']
PLUS=[f'{m}-B-{s}-331' for s in SEED for m in EXTRA]
REORDER=[x[:-3]+'907' for x in MAIN]
CARM=[f'read-mean-C-{s}-331' for s in SEED]

def fingerprint(w):
    h=hashlib.sha256()
    for k in sorted(w):
        h.update(k.encode());h.update(w[k].tobytes())
    return h.hexdigest()

def plan(order,n=8192):
    ix=list(range(n))
    random.Random(331).shuffle(ix)
    batches=[ix[i:i+64] for i in range(0,n,64)]
    if order==907: random.Random(order).shuffle(batches)
    return batches

def pack(c,rows):
    b=inputs(c,[(t,q) for t,q,*_ in rows])
    y=np.array([address(t,a) for t,q,a,*_ in rows])
    return b,y

def init(name):
    m,o,a,s,r=name.split('-')[:5]
    return model(m,seed=int(s))

def compact(w,ix):
    return {k:(v[ix] if k=='E' else v) for k,v in w.items()}

def restore(name,path):
    w=init(name)
    with np.load(path,allow_pickle=False) as a:
        for k in w:
            if k=='E':w[k][a['ix']]=a[k]
            else:w[k][...]=a[k]
        assert fingerprint(w)==str(a['full'])
    return w

def checkpoint(path,meta,history,ix,states):
    p={label+k:t for label,state in zip('wmv',states) for k,t in compact(state,ix).items()}
    save(path,dict(**p,ix=ix,meta=json.dumps(meta),history=json.dumps(history)))

def resume(path,meta,states):
    with np.load(path,allow_pickle=False) as a:
        if meta!=json.loads(str(a['meta'])):raise ValueError('incompatible restart')
        for label,state in zip('wmv',states):
            for k in state:
                if k=='E': state[k][a['ix']]=a[label+k]
                else: state[k][...]=a[label+k]
        return json.loads(str(a['history']))

def step(w,m,v,b,y,mode,offset,i):
    t=time.perf_counter()
    z,g=objective(w,mode,b,y,offset=offset)
    lr=lr_at(i,128,.0008)
    gn=adam(w,m,v,g,y.size,i,lr)
    if not np.isfinite(z+gn):raise FloatingPointError(i)
    return dict(step=i,loss=float(z/y.size),lr=lr,gn=gn,positions=int(sum(b[2]+1)),labels=int(y.size),
        seconds=time.perf_counter()-t,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def probe(w,mode,off,c,rows):
    hits=[]
    for i in range(0,len(rows),32):
        subset=rows[i:i+32]
        b,y=pack(c,subset)
        pred=objective(w,mode,b,offset=off)
        hits.extend([extract(r[0],*p)==r[2] for r,p in zip(subset,pred)])
    return hits

def train(name,stop=128,checkpoint_every=32):
    start=time.perf_counter()
    mode,off,arm,seed,order=name.split('-')[:5]
    out=OUT/name
    out.mkdir(exist_ok=True,parents=True)
    c=prepare('char')
    dat=get('train')
    rows=train_rows(dat,arm)
    batches=plan(int(order))
    if name.endswith('tiny'):
        # 16 clusters x mirror = 32 groups, sample each twice per four consecutive updates.
        batches=plan(331,128)*64
    assert len(batches)==128
    b,y=pack(c,rows)
    ix=np.unique(b[0])
    assert len(ix)<256
    w=init(name)
    params=sum(v.size for v in w.values())
    assert params==7082240
    meta=dict(name=name,parameters=params,initial=fingerprint(w),batch=key(json.dumps(batches)),
        input_hash=key(json.dumps([r[:3] for r in rows])),files={p.name:digest(p) for p in (
          DIR/'fit3.py',DIR/'p3data.py',ROOT/'phase2/address.py',ROOT/'modern/net.py',ROOT/'modern/pilot.py',ROOT/'modern/pointer.py',ROOT/'next.json',REP/'data.json')})
    weights=out/'model.npz'
    if (out/'done.json').exists():
        old=json.loads((out/'done.json').read_text())
        assert old['meta']==meta and digest(weights)==old['sha256']
        return
    m,v=[{k:np.zeros_like(t) for k,t in w.items()} for _ in range(2)]
    path=out/'resume.npz'
    hist=resume(path,meta,[w,m,v]) if path.exists() else []
    for i,ids in enumerate(batches,1):
        if i<=len(hist): continue
        if i>stop: break
        rec=step(w,m,v,tuple(z[ids] for z in b),y[ids],mode,off,i)
        hist.append(rec)
        if i%16==0 or i==stop:
            print(name,i,round(rec['loss'],6),round(sum(x['seconds'] for x in hist),1),flush=True)
            write(out/'curve.json',hist)
            if i<128 and (i==stop or (checkpoint_every and i%checkpoint_every==0)):
                if shutil.disk_usage(OUT).free>90*2**20:
                    checkpoint(path,meta,hist,ix,[w,m,v])
                else: print('disk reserve, retaining previous checkpoint',flush=True)
    if len(hist)<128:return
    del m,v
    own=probe(w,mode,off,c,rows[:256] if not name.endswith('tiny') else rows[:128])
    canonical=probe(w,mode,off,c,list(records(dat[:32 if not name.endswith('tiny') else 16],'same')))
    h=fingerprint(w)
    if shutil.disk_usage(OUT).free<30*2**20:raise OSError('disk reserve')
    tmp=out/'pack.tmp'
    with tmp.open('wb') as f: np.savez_compressed(f,ix=ix,full=h,**compact(w,ix))
    os.replace(tmp,weights)
    assert fingerprint(restore(name,weights))==h
    write(out/'done.json',dict(meta=meta,sha256=digest(weights),full=h,trained_rows=len(ix),
          own=sum(own),n_own=len(own),probe=sum(canonical),n_probe=len(canonical),four=int(np.array(canonical).reshape(-1,4).all(1).sum()),
          inputs=sum(x['positions'] for x in hist),labels=sum(x['labels'] for x in hist),
          seconds=sum(x['seconds'] for x in hist),last_process_seconds=time.perf_counter()-start,
          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    write(out/'probe.json',dict(own=own,canonical=canonical))
    path.unlink(missing_ok=True)
    print('complete',name,sum(own),sum(canonical),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--stop',type=int,default=128)
    p.add_argument('--every',type=int,default=32)
    a=p.parse_args()
    train(a.name,a.stop,a.every)
