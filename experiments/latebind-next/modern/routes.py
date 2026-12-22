"""Check whether tracing possession edges is actually necessary."""
import random, re, argparse
from collections import Counter, defaultdict
from common import RUN, write, digest, dump
from evaluate import examples, norm
from contrast import batch_score
from decode import choose, load, generate, prompt, Codec, np
from tokenizer import END

def solve(text,q):
    """Text-only pointer table. Return city with its ordered evidence sentence IDs."""
    link={}
    for j,s in enumerate(text.rstrip('。').split('。'),1):
        outer,inner=re.split('装着|运抵',s)
        if '运抵' in s:
            inner,outer=outer,inner
        assert inner not in link
        link[inner]=(outer,j)
    x=q.removesuffix('送到了哪座城市？')
    seen=set()
    proof=[]
    while x in link:
        if x in seen: raise ValueError('cycle')
        seen.add(x)
        x,i=link[x]
        proof.append(i)
    return x,proof

def pairs():
    rng=random.Random(8013)
    for depth in [1,2,4,6,8,12]:
        for j in range(64):
            items=rng.sample(['地图','钥匙','围巾','相机','手表','笔记本'],2)
            ends=rng.sample(['上海','北京','广州','成都','武汉','南京','杭州','青岛'],2)
            boxes=[str(i)+'号箱' for i in rng.sample(range(1,31),depth*2)]
            paths=[[items[i]]+boxes[i::2] for i in range(2)]
            # Permute descriptions, not events. The city facts remain fixed.
            order=rng.sample(range(2*depth),2*depth)
            swap=rng.randrange(depth)
            cities=[f'{p[-1]}运抵{z}。' for p,z in zip(paths,ends)]
            rng.shuffle(cities)
            side=rng.randrange(2)
            question=items[side]+'送到了哪座城市？'
            pair=[]
            for flip in (0,1):
                edges=[]
                for i,p in enumerate(paths):
                    for k in range(depth):
                        parent=paths[i^(flip and k==swap)][k+1]
                        edges.append(f'{parent}装着{p[k]}。')
                text=''.join(edges[i] for i in order)+''.join(cities)
                city,proof=solve(text,question)
                assert city==ends[side^flip] and len(proof)==depth+1
                pair.append(dict(text=text,q=question,answer=city,evidence=proof))
            assert Counter(pair[0]['text'])==Counter(pair[1]['text'])
            yield dict(depth=depth,swap=swap,variants=pair)

def verify():
    data=list(pairs())
    assert len(set(r['text'] for p in data for r in p['variants']))==len(data)*2
    file=RUN/'routes.jsonl'
    dump(file,data)
    old=[r for r in examples('scenes-challenge') if r['kind']=='链条' and r['i']==0]
    simple=sum(re.findall(r'运抵(..)。',r['text'])[-1]==r['refs'][0] for r in old)
    docs=[r for p in data for r in p['variants']]
    last=sum(r['text'][-3:-1]==r['answer'] for r in docs)
    out=dict(original_first_questions=len(old),original_destination_hits=simple,
             new_questions=len(docs),new_last_destination_hits=last,
             new_trace_hits=len(docs),sha256=digest(file))
    write(RUN/'routes-check.json',out)
    print(out)

def test(mode):
    path,meta=choose(mode)
    w,c=load(path),Codec.load()
    data=list(pairs())
    stats=defaultdict(list)
    for start in range(0,len(data),4):
        prompts,rows=[],[]
        batch=data[start:start+4]
        for pair in batch:
            variants=pair['variants']
            opts=[c.encode(r['answer'])+[END] for r in variants]
            for v in variants:
                x,t=prompt(c,v['text'],v['q'])
                assert t==v['text']
                prompts.append(x)
                rows.extend((x,y) for y in opts)
        answers=generate(w,mode,c,prompts,limit=8)
        values=batch_score(w,mode,rows).reshape(len(batch),4)
        for i,(pair,(aa,ab,ba,bb)) in enumerate(zip(batch,values)):
            diff=(aa-ab)+(bb-ba)
            ok=[norm(answers[2*i+k])==r['answer'] for k,r in enumerate(pair['variants'])]
            row=[sum(ok)/2,all(ok),float(diff>1e-5)+.5*float(abs(diff)<=1e-5),abs(diff)<=1e-5]
            for key in ('all',str(pair['depth'])): stats[key].append(row)
    summary={k:dict(pairs=len(v),**dict(zip(('em','both','assignment','ties'),np.mean(v,axis=0).tolist())))
             for k,v in stats.items()}
    write(RUN/('routes-'+mode+'.json'),dict(**meta,weights_sha256=digest(path),scores=summary))
    print(mode,summary['all'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',nargs='?')
    args=p.parse_args()
    if args.mode: test(args.mode)
    else: verify()
