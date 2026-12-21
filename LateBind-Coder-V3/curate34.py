"""Mine previously unused short OpenCoder tasks with three or more literal checks."""
import json,sys
from collections import Counter
from pathlib import Path
from grade import sandbox, grade
from prepare32 import rows,sha
from curate32 import parse
from binding32 import codec
from variants34 import prior
from prepare_r1 import normalize,structure
from dataset import canonical


def collect(d):
    folder=Path('runs/v32-100m')
    src=folder/'educational.jsonl'
    assert sha(src)=='59477d3e90882f30f34bd44096064bab67d560a9106b7eca9ce6d159d5f94dea'
    c=codec(d/'data')
    tasks,bodies,blocked,_=prior()
    keys=set()
    for r in rows(folder/'selected.jsonl')+rows(d/'external34.jsonl'):
        keys.add(r['id'])
        tasks.add(normalize(r['task']))
        bodies.add(canonical(r['body']))
        blocked.add(structure(r['body']))
    n=0
    with (d/'candidates-opc.jsonl').open('x') as out:
        for line in src.open():
            try:
                v=json.loads(line)
                if 'opc-'+str(v['seq_id']) in keys or len(v['code'])>430:
                    continue
                r=parse(v,c)
                if not r or len(c.pair(r)[0])>190 or len(c.pair(r)[0])-c.pair(r)[1]>80:
                    continue
                task,body,shape=normalize(r['task']),canonical(r['body']),structure(r['body'])
                if task in tasks or body in bodies or shape in blocked or not task:
                    continue
                if any(s in r['task'] for s in ('>>>','assert ','def solve(','\x60\x60\x60')):
                    continue
                keys.add(r['id'])
                tasks.add(task);bodies.add(body);blocked.add(shape)
                print(json.dumps(dict(r,group='opc34')),file=out)
                n+=1
                if n==8000:
                    break
            except (ValueError,SyntaxError,TypeError,RecursionError,AttributeError,IndexError):
                continue
    print(n,sha(d/'candidates-opc.jsonl'))


def vet(d):
    items=rows(d/'candidates-opc.jsonl')
    scores=grade(sandbox(),[(r['sig']+'\n'+r['body'],r['tests']) for r in items])
    good=[r for r,(reason,n) in zip(items,scores,strict=True) if reason=='pass' and n==len(r['tests'])]
    with (d/'opc34.jsonl').open('x') as f:
        for r in good:
            print(json.dumps(r),file=f)
    print(Counter(t for t,_ in scores),len(good),sum(len(r['tests']) for r in good))


if __name__=='__main__':
    {'vet':vet,'collect':collect}[sys.argv[1]](Path(sys.argv[2]))
