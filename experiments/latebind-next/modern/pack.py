"""Whole QA records and natural LM segments. Output X, Y (-1 ignored), document id."""
import random, json, collections
import numpy as np
from common import RUN, ROOT, digest, read, write, key
from tokenizer import Codec, BOS,EOS,CTX,Q,A,END,TURN

CONFIG=json.loads((ROOT/'next.json').read_text())
T=CONFIG['context']

def lm(c,split):
    for r in read(RUN/(split+'.jsonl')):
        # Split long articles only between code points, reserving BOS/EOS.
        ids=c.encode(r['text'])+[EOS]
        while ids:
            n=min(T,len(ids))
            if n<len(ids):
                while 8+128<=ids[n]<8+192: n-=1
            yield 'text',[BOS]+ids[:n-1],ids[:n]
            ids=ids[n:]

def question(c,text,qs,turns=False):
    prefix=[BOS,CTX]+c.encode(text)
    mask=[False]*len(prefix)
    for i,(q,a) in enumerate(qs):
        t=([TURN] if i and turns else [])+[Q]+c.encode(q)+[A]
        z=c.encode(a)+[END]
        prefix+=t+z
        mask+=[False]*len(t)+[True]*len(z)
    return prefix[:-1],[t if m else -1 for t,m in zip(prefix[1:],mask[1:])]

def scene_examples(c):
    for i,r in enumerate(read(RUN/'scenes-train.jsonl')):
        if (i//16)%2:
            # Only preceding turns, never the current answer, enter the prompt.
            x,y=question(c,r['text'],r['qa'],True)
            yield 'turns',x,y
        else:
            for qa in r['qa']:
                x,y=question(c,r['text'],[qa])
                yield 'single',x,y

def article_examples(c):
    for r in read(RUN/'train.jsonl'):
        for q in r['qa']:
            x,y=question(c,r['text'],[(q['q'],q['a'][0])])
            if len(x)<=T: yield 'reading',x,y

def schedule(c,seed):
    rng=random.Random(seed)
    text=list(lm(c,'train'))
    synth=list(scene_examples(c))
    reads=list(article_examples(c))
    rng.shuffle(reads)
    # Leave room for reading QA. Do not duplicate language-model segments.
    rng.shuffle(synth)
    total=CONFIG['pilot_tokens']
    left=total-sum(len(x) for _,x,_ in text)
    pool=[]
    for src,cap in [(synth,round(.30*total)),(reads,left)]:
        remaining=min(cap,left)
        for row in src:
            n=len(row[1])
            if n<=remaining:
                pool.append(row)
                remaining-=n
                left-=n
            if remaining<16: break
    # Best-fit one-dimensional bins. Fill residual holes with fresh, short QA.
    def arrange(records):
        bins=[]
        free=collections.defaultdict(list)
        for row in sorted(records,key=lambda r:-len(r[1])):
            n=len(row[1])
            if n>T: raise ValueError('oversize record')
            for size in range(n,T+1):
                if free[size]:
                    idx=free[size].pop()
                    break
            else:
                idx=len(bins)
                bins.append([])
                size=T
            free[size-n].append(idx)
            bins[idx].append(row)
        return bins
    # Use one uninterrupted input budget. Roll excess records into a queue to
    # fill spare positions. Subdivide LM segments instead of padding the batch.
    if left:
        used={tuple(x) for _,x,_ in pool}
        row=next(z for z in reads if tuple(z[1]) not in used and len(z[1])>=left)
        pool.append(row)
        trim=len(row[1])-left
        while trim:
            k,x,y=text.pop()
            if len(x)>trim:
                text.append((k,x[:-trim],y[:-trim]))
                break
            trim-=len(x)
    chunks=arrange(pool)
    count=total//T
    assert len(chunks)<=count
    chunks.extend([] for _ in range(count-len(chunks)))
    rng.shuffle(text)
    # Language-model splits get a new BOS. The first target remains supervised.
    data=np.empty((count,T,3),np.int32)
    totals=collections.Counter()
    for i,parts in enumerate(chunks):
        space=T-sum(len(x) for _,x,_ in parts)
        while space:
            kind,x,y=text.pop()
            n=min(len(x),space)
            parts.append((kind,x[:n],y[:n]))
            if n<len(x): text.append((kind,[BOS]+x[n+1:],y[n:]))
            space-=n
        rng.shuffle(parts)
        at=0
        for j,(kind,x,y) in enumerate(parts):
            n=len(x)
            data[i,at:at+n,0]=x
            data[i,at:at+n,1]=y
            data[i,at:at+n,2]=j
            totals[kind]+=n
            totals[kind+'_labels']+=sum(v>=0 for v in y)
            at+=n
        assert at==T
    assert not text and np.all(data[:,0,0]==BOS)
    np.random.default_rng(seed).shuffle(data)
    return data,dict(totals)

def validation(c,split,n):
    rows=list(lm(c,split))
    random.Random(174).shuffle(rows)
    a=np.zeros((n,T,3),np.int32)
    a[:,:,1]=-1
    for i,(_,x,y) in enumerate(rows[:n]):
        a[i,:len(x),0]=x
        a[i,:len(y),1]=y
    return a

if __name__=='__main__':
    c=Codec.load()
    data,counts=schedule(c,11)
    report=dict(counts=counts,seed=11,vocab=digest(RUN/'vocab.json'),inputs=int(data[:,:,0].size),
        labels=int((data[:,:,1]>=0).sum()),fingerprint=key(data.tobytes().hex()))
    np.save(RUN/'packed.npy',data)
    np.save(RUN/'validation.npy',validation(c,'tune',32))
    write(RUN/'packed.json',report)
    print(report)
