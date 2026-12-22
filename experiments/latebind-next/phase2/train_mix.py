"""One pass, identical batch membership. Save parameters and optimizer atomically."""
from mixture import *
from common import RUN,ROOT,digest,key,write,read
from shortcuts import REPORT,OUT
from pilot import lr_at,adam,save
from segmentation import prepare
import argparse,json,time,random,resource
from pathlib import Path

def schedule(rows):
    rng=random.Random(339)
    rng.shuffle(rows)
    blocks=[]
    for j in range(0,len(rows),2048):
        group=sorted(rows[j:j+2048],key=lambda r:len(r['text'])+len(r['q'])+len(r['a']))
        blocks.extend(group[k:k+64] for k in range(0,len(group),64))
    rng.shuffle(blocks)
    return blocks

def train(mode,head,seed,stop=512,dest=OUT):
    dest.mkdir(exist_ok=True,parents=True)
    stem=dest/f'mix-{mode}-{head}-{seed}'
    weights=stem.with_suffix('.npz')
    resume=stem.with_suffix('.resume')
    data=OUT/'train.jsonl'
    assert digest(data)==json.loads((REPORT/'composition.json').read_text())['train']['sha256']
    blocks=schedule(list(read(data)))
    assert len(blocks)==512
    meta=dict(mode=mode,head=head,seed=seed,peak=.0008,steps=len(blocks),
        order=key(json.dumps([[r['group'] for r in b] for b in blocks])),fingerprints={
            f.name:digest(f) for f in [data,RUN/'vocab.json',ROOT/'next.json',ROOT/'modern/net.py',ROOT/'modern/pilot.py',
                                     Path(__file__),ROOT/'phase2/composition.py',ROOT/'phase2/mixture.py']})
    w=init_model(mode,seed)
    meta['parameters']=sum(v.size for v in w.values())
    assert meta['parameters']==7082240
    c=prepare('char')
    m,v=[{k:np.zeros_like(p) for k,p in w.items()} for _ in range(2)]
    hist=[]
    if weights.exists():
        old=json.loads(stem.with_suffix('.json').read_text())
        if old['meta']!=meta or old['sha256']!=digest(weights): raise RuntimeError('mismatch')
        return
    if resume.exists():
        with np.load(resume,allow_pickle=False) as z:
            if json.loads(str(z['meta']))!=meta: raise ValueError('changed inputs or code')
            hist=json.loads(str(z['hist']))
            for prefix,state in zip('wmv',[w,m,v]):
                for k in w: state[k][...]=z[prefix+k]
    for step,rows in enumerate(blocks,1):
        if step<=len(hist): continue
        if step>stop: break
        t0=time.monotonic()
        loss=n=positions=0
        acc=None
        # Limit padded footprint for the long end of the distribution.
        micro=8 if max(len(r['text']) for r in rows)>120 else 16
        for off in range(0,len(rows),micro):
            b=pack(c,rows[off:off+micro],head)
            positions+=int(b[3][:,2].sum())
            z,count,g=objective(w,mode,b,head)
            loss+=float(z)
            n+=int(count)
            if acc is None: acc=g
            else:
                for k in g: acc[k]+=g[k]
            del g
        lr=lr_at(step,len(blocks),meta['peak'])
        grad_norm=adam(w,m,v,acc,n,step,lr)
        del acc
        if not np.isfinite(loss): raise FloatingPointError(step)
        hist.append(dict(step=step,loss=loss/n,labels=n,positions=positions,examples=len(rows),
            seconds=time.monotonic()-t0,gradient=grad_norm,lr=lr,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if step%16==0 or step in (1,stop):
            print(stem.name,step,round(loss/n,4),round(sum(h['positions'] for h in hist)/sum(h['seconds'] for h in hist)),flush=True)
            state={prefix+k:p for prefix,group in zip('wmv',[w,m,v]) for k,p in group.items()}
            save(resume,dict(**state,meta=json.dumps(meta),hist=json.dumps(hist)))
            write(stem.with_suffix('.history'),hist)
    if len(hist)==len(blocks):
        save(weights,w)
        summary={k:sum(h[k] for h in hist) for k in ('positions','labels','seconds','examples')}
        write(stem.with_suffix('.json'),dict(meta=meta,sha256=digest(weights),**summary,
            peak_kib=max(h['peak_kib'] for h in hist)))
        # Keep the optimizer state for the four primary models.
        if mode!='read' or seed!=11: resume.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=CFG['models'])
    p.add_argument('head',choices=HEADS)
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--stop',type=int,default=512)
    p.add_argument('--dest',type=Path,default=OUT)
    a=p.parse_args()
    train(a.mode,a.head,a.seed,a.stop,a.dest)
