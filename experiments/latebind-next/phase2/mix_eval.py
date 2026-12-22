"""Free decoding. The evaluator and prompts are deliberately separate."""
import argparse,time,json,collections,resource
from common import digest,write,read,dump
from composition import PROBES
from segmentation import prepare
from shortcuts import OUT,REPORT,UNKNOWN,CONFLICT
from inference import answer,load
from evaluate import f1
from math import fsum

def category(r):
    if r['kind']=='cmrc': return 'cmrc'
    if r['a'] in (UNKNOWN,CONFLICT): return 'special'
    return 'literal' if r['a'] in r['text'] else 'composed'

def metric(rows,answers):
    cat=collections.defaultdict(list)
    groups=collections.defaultdict(list)
    shape=collections.Counter()
    for r,z in zip(rows,answers,strict=True):
        y=r['a']
        refs=r.get('refs',[y])
        hit=z in refs
        score=max(f1(z,x) for x in refs)
        keys=[category(r)]
        if r['kind']!='cmrc':
            keys+=['all_synthetic',r['kind'],'form-new' if r['novel'] else 'form-familiar']
            groups[r['group']].append(hit)
        else: keys.append('visible' if any(a in r['text'] for a in refs) else 'hidden')
        for k in keys:
            cat[k].append((hit,score))
        for label,name in ((UNKNOWN,'unknown'),(CONFLICT,'conflict')):
            shape[name+'_tp']+=int(z==y==label)
            shape[name+'_true']+=int(y==label)
            shape[name+'_called']+=int(z==label)
    assert all(len(v)==2 for v in groups.values())
    return dict(by_type={k:dict(n=len(v),hits=sum(t for t,s in v),em=sum(t for t,s in v)/len(v),
                                f1=fsum(s for t,s in v)/len(v)) for k,v in cat.items()},
                pairs=len(groups),both=sum(map(all,groups.values())),
                pair_accuracy=sum(map(all,groups.values()))/max(1,len(groups)),
                counts=shape,distinct=len(set(answers)))

def run(mode,head,seed,split):
    name=f'mix-{mode}-{head}-{seed}'
    path=OUT/(name+'.npz')
    info=json.loads(path.with_suffix('.json').read_text())
    assert info['sha256']==digest(path)
    w,c=load(path),prepare('char')
    f=OUT/(split+'.jsonl')
    assert digest(f)==json.loads((REPORT/'composition.json').read_text())[split]['sha256']
    rows=list(read(f))
    ids=sorted(range(len(rows)),key=lambda i:len(rows[i]['text'])+len(rows[i]['q']))
    pred=['']*len(ids)
    gates=[]
    t0=time.monotonic()
    for off in range(0,len(rows),32):
        ix=ids[off:off+32]
        prompts=[(rows[i]['text'],rows[i]['q']) for i in ix]
        ans,gate=answer(w,mode,head,c,prompts)
        gates.extend(gate)
        for i,z in zip(ix,ans,strict=True): pred[i]=z
    elapsed=time.monotonic()-t0
    report=metric(rows,pred)
    if split=='dev':
        pp=[(x,q) for x,q,_ in PROBES]
        raw=answer(w,mode,head,c,pp)[0]
        report['probes']=[dict(context=t,q=q,ref=y,answer=z) for (t,q,y),z in zip(PROBES,raw)]
    report.update(name=name,split=split,weights_sha256=info['sha256'],data_sha256=digest(f),
                  seconds=elapsed,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  mean_generator_gate=fsum(gates)/len(gates) if gates else None)
    dump(OUT/(name+'-'+split+'.answers'),pred)
    write(REPORT/(name+'-'+split+'.json'),report)
    print(name,split,report['by_type']['all_synthetic'],report['pair_accuracy'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode')
    p.add_argument('head')
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--split',default='dev',choices=['dev','confirm'])
    a=p.parse_args()
    run(a.mode,a.head,a.seed,a.split)
