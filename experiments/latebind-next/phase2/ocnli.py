"""Separate noncommercial research pool. No OCNLI text in exported model artifacts."""
import json,hashlib,re,collections
from common import RAW,read,write,digest,key,dump,RUN
from corpus import clean,canon
from shortcuts import OUT,REPORT
from tokenizer import Codec
from pathlib import Path

SOURCE=dict(repo='CLUEbenchmark/OCNLI',rev='b53efdee17257a5c33993cf6fcf8ffff0497ea0e',
 path='data/ocnli/train.50k.json',sha256='cb47a6c00105bfb49bbb791dd537b284d3138f9f1ad5cd1e187afc470ff004e0',
 license='CC BY-NC 2.0',credit='Hu, Richardson, Xu, Li, Kuebler & Moss (2020), OCNLI',
 role='segregated noncommercial research only; no mixing with exported checkpoints',
 terms='https://github.com/CLUEbenchmark/OCNLI/blob/b53efdee17257a5c33993cf6fcf8ffff0497ea0e/README.md#license')

def build():
    p=RAW/'ocnli-50k.jsonl'
    if not p.exists():
        import urllib.request
        from common import atomic
        url='https://raw.githubusercontent.com/{repo}/{rev}/{path}'.format(**SOURCE)
        b=urllib.request.urlopen(url,timeout=120).read(30000000)
        if hashlib.sha256(b).hexdigest()!=SOURCE['sha256']: raise ValueError('source changed')
        atomic(p,b)
    assert digest(p)==SOURCE['sha256']
    c=Codec.load()
    banned={canon(r['text']) for s in ['train','tune','public_dev','dialog_dev'] for r in read(RUN/(s+'.jsonl'))}
    groups={}
    removed=collections.Counter()
    raw=0
    private=re.compile(r'\d{7}|@|https?://|www\.')
    for r in read(p):
        raw+=1
        a,b=clean(r['sentence1'] or ''),clean(r['sentence2'] or '')
        y=r['label']
        if y not in ('entailment','neutral','contradiction') or not r['genre']:
            removed['label_or_genre']+=1
            continue
        if not 7<=len(canon(a))<=240 or not 3<=len(canon(b))<=120 or private.search(a+b):
            removed['length_or_private_pattern']+=1
            continue
        x=canon(a),canon(b)
        if any(t in banned for t in x):
            removed['prior_exact']+=1
            continue
        if x in groups:
            removed['duplicate_pair']+=1
            if groups[x] and groups[x]['label']!=y:
                groups[x]=None
                removed['ambiguous']+=1
            continue
        groups[x]=dict(premise=a,hypothesis=b,label=y,genre=r['genre'])
    # Union premise and hypothesis strings. Neither role can cross the split boundary.
    parents={}
    def find(x):
        parents.setdefault(x,x)
        while x!=parents[x]:
            parents[x]=parents[parents[x]]
            x=parents[x]
        return x
    for (a,b),z in groups.items():
        if z:
            u,v=find(a),find(b)
            parents[max(u,v)]=min(u,v)
    bins=collections.defaultdict(list)
    for (a,b),z in groups.items():
        if z:
            assert find(a)==find(b)
            k=int(key('nli2|'+find(a))[:8],16)%100
            bins['reserve' if k<10 else 'dev' if k<20 else 'pool'].append(z)
    result=dict(source=SOURCE,raw=raw,removed=removed,parts={})
    checked=set()
    for s,rows in bins.items():
        f=OUT/('private-ocnli-'+s+'.jsonl')
        dump(f,rows)
        texts={r[k] for r in rows for k in ('premise','hypothesis')}
        strings=set(map(canon,texts))
        assert not strings & checked
        checked.update(strings)
        result['parts'][s]=dict(pairs=len(rows),strings=len(strings),genre=collections.Counter(r['genre'] for r in rows),
            distinct_text_tokens=sum(len(c.encode(t)) for t in texts),sha256=digest(f))
    assert sum(removed.values())+sum(map(len,bins.values()))==raw
    write(REPORT/'ocnli.json',result)
    print(result['parts'])
if __name__=='__main__': build()
