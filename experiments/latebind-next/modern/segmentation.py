"""Post-hoc segmentation check. Isolated from the trial and external diagnostics."""
import random, argparse
from common import RUN, write
from net import init, np
from pilot import adam, lr_at
from decode import Codec, generate, prompt
from pack import question
from scenes import cases, UNKNOWN, CONFLICT
from evaluate import norm, examples
from net import objective

def prepare(setting):
    codec=Codec.load()
    if setting=='char':
        # Only disable merges. Keep byte fallback, embedding indices and softmax size.
        codec.ids={k:v for k,v in codec.ids.items() if len(k)==1}
    return codec

def evaluate(codec,w,mode,pairs):
    prompts=[prompt(codec,t,q)[0] for t,q,a in pairs]
    pred=[]
    for j in range(0,len(pairs),32):
        pred+=generate(w,mode,codec,prompts[j:j+32],limit=10)
    good=[norm(a)==norm(z) for (_,_,a),z in zip(pairs,pred)]
    names=[ok for (_,_,a),ok in zip(pairs,good) if a not in (UNKNOWN,CONFLICT)]
    return dict(n=len(good),em=sum(good)/len(good),concrete_n=len(names),
                concrete_em=sum(names)/len(names),distinct=len(set(pred)))

def run(mode,setting):
    c=prepare(setting)
    rng=random.Random(227)
    rows=list(examples('scenes-train'))
    training=rng.sample(rows,8192)
    data=[question(c,r['text'],[(r['q'],r['refs'][0])]) for r in training]
    # Sort locally within groups of 512 for padding, then shuffle entire batches.
    batches=[]
    for j in range(0,len(data),512):
        part=[data[k] for k in sorted(range(j,j+512),key=lambda k:
            len(training[k]['text'])+len(training[k]['q']))]
        batches.extend(part[i:i+64] for i in range(0,len(part),64))
    rng.shuffle(batches)
    w=init(mode,11)
    m,v=[{k:np.zeros_like(p) for k,p in w.items()} for _ in range(2)]
    trace=[]
    positions=labels=0
    for i,part in enumerate(batches,1):
        a=np.zeros((64,max(len(x) for x,y in part),3),dtype=np.int32)
        a[:,:,1]=-1
        for j,(x,y) in enumerate(part):
            a[j,:len(x),0],a[j,:len(y),1]=x,y
            positions+=len(x)
        loss,n,hits,g=objective(w,mode,a)
        labels+=n
        adam(w,m,v,g,n,i,lr_at(i,len(batches),.0008))
        del g
        trace.append(loss/n)
        if i%16==0: print(i,round(sum(trace[-16:])/16,4),flush=True)
    local=[(r['text'],r['q'],r['refs'][0]) for r in training[:512]]
    texts={r['text'] for r in rows}
    fresh=[(r['text'],q,a) for r in cases('train',128,331) for q,a in r['qa']]
    assert all(t not in texts for t,q,a in fresh)
    held=[(r['text'],r['q'],r['refs'][0]) for r in examples('scenes-tune')]
    report=dict(mode=mode,setting=setting,updates=len(trace),examples=len(data),
                inputs=positions,labels=labels,train_probe=evaluate(c,w,mode,local),
                same_style=evaluate(c,w,mode,fresh),tune=evaluate(c,w,mode,held))
    write(RUN/f'ablate-{mode}-{setting}.json',report)
    print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['read','attention'])
    p.add_argument('setting',choices=['original','char'])
    args=p.parse_args()
    run(args.mode,args.setting)
