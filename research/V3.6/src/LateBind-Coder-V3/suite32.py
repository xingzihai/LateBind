"""Fixed development probes. No H1 access."""
from collections import Counter
import json
from pathlib import Path
import random
import re

from binding32 import codec, names
from prepare32 import rows, sha
from challenge import requests
from audit import archived
from grade import PROTOCOL
from dataset import canonical


def change(r, mapping, split):
    def sub(m):
        return mapping.get(m[0], m[0])
    out=dict(r,split=split)
    out.pop('change',None)
    for k in ('task','sig','body'):
        out[k]=re.sub(r'\b[A-Za-z_][A-Za-z0-9_]*\b', sub, r[k])
    if 'name' in out:
        out['name']=mapping[out['name']]
    return out


def save(p,items):
    with p.open('x') as f:
        for r in items:
            print(json.dumps(r),file=f)
    print(p.name,len(items),sha(p))


def main(d):
    dev=Path('runs/r1-v1/dev-r1.jsonl')
    assert sha(dev)==PROTOCOL['dev_sha256']
    c=codec(d/'data')
    ids=set(json.loads((d/'data/train-names.json').read_text()))
    examples=rows(dev)
    iid=[r for r in examples if r['split']=='iid']
    # 32 names, 10 to 44 characters, unseen in all training signatures.
    rnd=random.Random(76233)
    def fresh(i):
        value='v32_'+''.join(rnd.choices('abcdefghijklmnopqrstuvwxyz0123456789',k=6+i%35))
        assert value not in ids
        return value
    single=[change(r,{r['name']:fresh(i)},'fresh') for i,r in enumerate(iid)]
    extras=rows(d/'data/exercises.jsonl')
    pair=[r for r in extras if r['id'].startswith('pair-difference-') and r['id'].endswith('False')]
    order=rnd.sample(pair,32)
    double=[]
    for i,r in enumerate(order):
        a,b=fresh(i),fresh(31-i)
        double.append(change(r,{'left':a,'right':b},'two'))
        switched=change(r,{'left':a,'right':b},'swap')
        switched['sig']=f'def solve({b}, {a}):'
        # Reverse argument order in the test inputs, while the task stays unchanged.
        import ast
        switched['tests']=[[repr(ast.literal_eval(args)[::-1]),expect] for args,expect in r['tests']]
        double.append(switched)
    save(d/'dev32.jsonl',examples+single+double)
    save(d/'reg32.jsonl',[dict(r,split=r['group']) for r in archived()[0] if r['group'] in 'ABC'])
    wave=[change(r,{r['name']:fresh(i)},'traffic') for i,r in enumerate(requests())]
    assert len({tuple(c.prompt(r)) for r in wave})==128
    assert len({len(c.prompt(r)) for r in wave})==1
    assert len({r['sig'] for r in wave})==128
    pool=rows(Path('runs/r1-v1/candidate/train.jsonl'))+rows(d/'data/verified.jsonl')+extras
    bodies={canonical(r['body']) for r in wave+examples}
    assert not any(canonical(b) in bodies for b in set(r['body'] for r in pool))
    save(d/'traffic32.jsonl',wave)
    print('lengths',Counter(len(c.prompt(r)) for r in wave),'signatures',len(ids))


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
