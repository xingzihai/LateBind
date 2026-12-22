"""Prepare V3.4 in stages. Does not load H3. Every new answer must be verifiable."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,shutil
from labels34 import labels
from parent34 import OLD
from phrases34 import make
from compose34 import examples
from binding32 import codec,names
from dataset import canonical
from prepare32 import sha,rows
from prepare_r1 import normalize,structure
from grade32 import references
from grade import grade,sandbox
from variants34 import prior

SUITES=('dev32','new33','extra33','reg32','legacy32','traffic32','h1','h2')


def save(p,items):
    with p.open('x') as f:
        for r in items:
            print(json.dumps(r),file=f)


def stage(d):
    for label in SUITES:
        src=OLD/(label+'.jsonl')
        with (d/src.name).open('xb') as f:
            f.write(src.read_bytes())
    save(d/'novel34.jsonl',make(False))
    held=[r for k in (*SUITES,'novel34') for r in rows(d/(k+'.jsonl'))]
    forbidden={structure(r['body']) for r in held}
    chosen=[r for r in examples() if structure(r['body']) not in forbidden]
    save(d/'compose.jsonl',chosen)
    print(len(chosen),len({r['id'].split('-')[1] for r in chosen}))


def verify(d):
    cmd=sandbox()
    tests=rows(d/'novel34.jsonl')+rows(d/'compose.jsonl')
    references(cmd,tests)
    print('verified',sha(d/'novel34.jsonl'),sha(d/'compose.jsonl'))


def ace(d):
    tasks,bodies,blocked,_=prior()
    for file in ('external34','opc34','novel34','compose'):
        for r in rows(d/(file+'.jsonl')):
            tasks.add(normalize(r['task']))
            bodies.add(canonical(r['body']))
            blocked.add(structure(r['body']))
    chosen=[]
    for r in rows(Path('runs/v34-ace/candidates.jsonl')):
        shape=structure(r['body'])
        task=normalize(r['task'])
        if shape in blocked or task in tasks or canonical(r['body']) in bodies:
            continue
        blocked.add(shape)
        tasks.add(task)
        chosen.append(r)
    scores=grade(sandbox(),[(r['sig']+'\n'+r['body'],r['tests']) for r in chosen])
    selected=[r for r,(reason,n) in zip(chosen,scores,strict=True) if reason=='pass' and n==len(r['tests'])]
    save(d/'ace34.jsonl',selected)
    print(len(chosen),Counter(r for r,_ in scores),len(selected),sum(len(r['tests']) for r in selected))


def additions(d):
    yield from make(True)
    for file in ('compose','external34','opc34','ace34'):
        yield from rows(d/(file+'.jsonl'))


def pack(d):
    data=d/'data'
    c=codec(data)
    old=json.loads((OLD/'data/manifest.json').read_text())
    assert sha(data/'parent.jsonl')=='ae39c965b2c463529e4ee53899304a7761ef0cd3685e90f8b2c62d08cb9527a8'
    held=[r for label in (*SUITES,'novel34') for r in rows(d/(label+'.jsonl'))]
    tasks={normalize(r['task']) for r in held}
    bodies={canonical(r['body']) for r in held}
    protected={x for r in held if r.get('split') in ('two','swap','fresh','traffic') for x in names(r['sig'])}
    stats=defaultdict(Counter)
    counts=Counter()
    out=d/'more.tmp'
    with out.open('w') as f:
        for r in additions(d):
            assert normalize(r['task']) not in tasks and canonical(r['body']) not in bodies,r['id']
            assert not protected.intersection(names(r['sig']))
            ids,p=c.pair(r)
            assert len(ids)<=320 and len(ids)-p<=128 and c.decode(ids[p:-1],r['sig'])==r['body'],r['id']
            lab=labels(r['sig']+'\n'+r['body'])
            group=r['group']
            pool=group if group in ('compose','phrases') else 'external34'
            stats[pool].update(rows=1,inputs=len(ids)-1,answers=len(ids)-p)
            counts[group]+=1
            print(json.dumps([pool,p,ids,lab],separators=(',',':')),file=f)
    assert not (data/'more.jsonl').exists()
    out.rename(data/'more.jsonl')
    manifest=dict(stats={**old['stats'],**stats},sources=counts,parent=sha(OLD/'data/manifest.json'),
                  hashes={f.name:sha(f) for f in sorted(data.iterdir()) if f.is_file()})
    with (data/'manifest.json').open('x') as f:
        json.dump(manifest,f,indent=2)
    print(stats,counts,sha(data/'manifest.json'))


if __name__=='__main__':
    {'stage':stage,'verify':verify,'ace':ace,'pack':pack}[sys.argv[1]](Path(sys.argv[2]))

