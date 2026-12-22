"""Score free text, not answer indices. No reference labels enter prompts."""
import argparse, collections, json, re, unicodedata, random
from common import RUN, read, write, dump
from scenes import UNKNOWN, CONFLICT

def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith('P'))

def f1(a,b):
    x,y=norm(a),norm(b)
    if not x or not y: return 0.
    overlap=sum((collections.Counter(x)&collections.Counter(y)).values())
    return 2*overlap/(len(x)+len(y))

def examples(split):
    for row in read(RUN/(split+'.jsonl')):
        if 'pair' in row:
            doc=row['pair']+'-'+str(row['flip'])
            for i,(q,a) in enumerate(row['qa']):
                yield dict(id=f'{doc}/{i}',doc=doc,group=row['pair'],kind=row['kind'],i=i,
                    text=row['text'],q=q,refs=[a],depth=row['depth'])
        else:
            for x in row['qa']:
                yield dict(id=x['id'],doc=row['id'],group=row['id'],kind='CMRC',
                           text=row['text'],q=x['q'],refs=x['a'],i=0,depth=0)

def score(items,pred,seed=411,boot=0):
    if not items or len({r['id'] for r in items})!=len(items): raise ValueError('empty or repeated ids')
    if set(pred)!={r['id'] for r in items}: raise ValueError('provide exactly one prediction per question')
    agg=collections.defaultdict(list)
    docs=collections.defaultdict(list)
    groups=collections.defaultdict(list)
    primary=collections.defaultdict(list)
    labels={k:[0,0,0] for k in (UNKNOWN,CONFLICT)}
    for r in items:
        a=pred[r['id']]
        if not isinstance(a,str): raise ValueError('answer must be a string')
        ok=bool(norm(a)) and any(norm(a)==norm(x) for x in r['refs'])
        hit=max(f1(a,x) for x in r['refs'])
        for lab,v in labels.items():
            y=lab in r['refs']
            guess=norm(a)==lab
            v[0]+=int(guess and y)
            v[1]+=int(guess)
            v[2]+=int(y)
        docs[r['doc']].append(ok)
        groups[r['group']].append(ok)
        if r['i']==0: primary[r['group']].append(ok)
        for key in ['all',r['kind']]+(['depth-'+str(r['depth'])] if r['depth'] else []):
            agg[key].append((ok,hit))
    stats={k:dict(n=len(v),em=sum(t[0] for t in v)/len(v),char_f1=sum(t[1] for t in v)/len(v)) for k,v in agg.items()}
    result=dict(questions=stats,docs=len(docs),all_in_doc=sum(map(all,docs.values()))/len(docs))
    if 'CMRC' not in agg:
        assert all(len(t)==6 for t in groups.values())
        result.update(macro_em=sum(stats[k]['em'] for k in stats if k!='all' and not k.startswith('depth-'))/
                      len({r['kind'] for r in items}),all_six=sum(map(all,groups.values()))/len(groups),
                      first_pair=sum(map(all,primary.values()))/len(primary),
                      special={k:dict(tp=t,predicted=p,true=n,f1=2*t/max(1,p+n)) for k,(t,p,n) in labels.items()})
    if boot:
        import numpy as np
        a=np.array([(sum(v),len(v)) for v in groups.values()])
        rng=np.random.default_rng(seed)
        ratios=[]
        for i in range(0,boot,100):
            n,d=a[rng.integers(len(a),size=(min(100,boot-i),len(a)))].sum(1).T
            ratios.extend(n/d)
        result['em_cluster95']=np.quantile(ratios,[.025,.975]).tolist()
    return result

def nearest(text,q):
    # A shallow baseline. No labels, template IDs, or hidden entity dictionaries.
    s=norm(q)
    def weight(t):
        z=norm(t)
        return sum(1 for i in range(len(s)-1) if s[i:i+2] in z)+len(set(s)&set(z))*.1
    sentence=max(re.split('[。！？；]',text),key=weight)
    if any(k in q for k in ('几','多','时间','哪年','何时','哪天','多少')):
        match=re.search(r'\d+(?:[.]\d+)?(?:年(?:\d+月(?:\d+日)?)?|月|日|人|个|岁|公里|米|%|次)?',sentence)
        if match: return match[0]
    parts=re.findall(r'[《「]([^》」]+)[》」]|(?:是|在|到|去|从|为|于)([\u4e00-\u9fff]{2,4})',sentence)
    return next((x or y for x,y in reversed(parts) if (x or y) not in q),sentence[-2:])

def predictions(path):
    out={}
    for r in read(path):
        if r['id'] in out: raise ValueError('duplicate id')
        out[r['id']]=r['answer']
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',default='tune',choices=['tune','public_dev','scenes-tune','scenes-challenge'])
    p.add_argument('--pred')
    p.add_argument('--export',action='store_true')
    args=p.parse_args()
    items=list(examples(args.split))
    if args.export:
        dump(RUN/(args.split+'.prompts.jsonl'),({k:r[k] for k in ('id','text','q')} for r in items))
    if args.pred:
        from pathlib import Path
        print(json.dumps(score(items,predictions(Path(args.pred)),boot=5000),ensure_ascii=False,indent=2))
    else:
        res={}
        for label,fn in [('overlap',nearest),('last2',lambda t,q:norm(t)[-2:]),('abstain',lambda t,q:UNKNOWN)]:
            y={r['id']:fn(r['text'],r['q']) for r in items}
            res[label]=score(items,y,boot=5000 if label=='overlap' else 0)
            print(args.split,label,res[label]['questions']['all'],res[label]['all_in_doc'])
        write(RUN/(args.split+'.baseline.json'),res)
