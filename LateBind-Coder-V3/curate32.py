"""Vet external examples as data. Only literal equalities are converted, never run assertions."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re

from audit import archived
from binding32 import codec, names
from dataset import canonical
from prepare_r1 import structure, normalize
from prepare32 import rows, sha
from grade import sandbox, grade

PARQUET = '59cc262e240140ca265655a8d14d2a0f28139164a8e532294308692408095759'


def parse(r, c):
    if not 10 <= len(r['instruction']) <= 560 or len(r['code'])>1100:
        return
    f, = ast.parse(r['code']).body
    if not isinstance(f, ast.FunctionDef) or f.name != r['entry_point'] or f.decorator_list:
        return
    a = f.args
    if (not 1 <= len(a.args) <= 5 or a.defaults or a.vararg or a.kwarg or a.posonlyargs or a.kwonlyargs
        or any(isinstance(n, (ast.Import, ast.ImportFrom,ast.Lambda,ast.While)) for n in ast.walk(f))):
        return
    if ast.get_docstring(f) is not None:
        f.body.pop(0)
    if not f.body or any(isinstance(n, ast.Name) and n.id==f.name for n in ast.walk(f)):
        return
    sig = 'def solve('+', '.join(arg.arg for arg in a.args)+'):'
    names(sig)
    body = '\n'.join('    '+line for line in ast.unparse(ast.Module(body=f.body,type_ignores=[])).splitlines())
    task = re.sub(r'\b'+re.escape(f.name)+r'\b', 'solve', r['instruction'].strip()) if len(f.name)>2 else r['instruction'].strip()
    row = dict(id='opc-'+str(r['seq_id']),group='educational',sig=sig,body=body,task=task)
    ids,p = c.pair(row)
    if len(ids)>320 or len(ids)-p>128 or c.decode(ids[p:-1],sig)!=body:
        return
    tests = {}
    for case in r['testcase']:
        if len(case)>1200:
            continue
        try:
            check, = ast.parse(case).body
            assert isinstance(check,ast.Assert)
            expr = check.test
            assert isinstance(expr,ast.Compare) and len(expr.ops)==1 and isinstance(expr.ops[0],ast.Eq)
            call = expr.left
            assert isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id==f.name
            assert not call.keywords and len(call.args)==len(a.args)
            args = tuple(map(ast.literal_eval,call.args))
            expected = ast.literal_eval(expr.comparators[0])
            assert all(not isinstance(v,(bytes,set,complex)) for v in (*args,expected))
        except (ValueError,SyntaxError,AssertionError,TypeError,RecursionError):
            continue
        if repr(args) in tests and tests[repr(args)]!=repr(expected):
            return
        tests[repr(args)] = repr(expected)
    if len(tests)>=3:
        return dict(row,tests=list(tests.items()))


def select(d):
    assert sha(d/'educational.parquet') == PARQUET
    c = codec(d/'data')
    base=Path('runs/r1-v1')
    reserved=rows(base/'dev-r1.jsonl')+archived()[0]+[r for split in ('dev','test') for r in rows(base/f'candidate/{split}.jsonl')]
    known=reserved+rows(base/'candidate/train.jsonl')+rows(d/'data/exercises.jsonl')
    tasks={normalize(r['task']) for r in known}
    bodies={canonical(body) for body in {r['body'] for r in known}}
    shapes={structure(r['body']) for r in reserved}
    counts=Counter()
    keys=set()
    with (d/'selected.jsonl').open('x') as out:
        for line in (d/'educational.jsonl').open():
            try:
                r=parse(json.loads(line), c)
                if not r:
                    continue
                body,task,shape=canonical(r['body']),normalize(r['task']),structure(r['body'])
                if body in bodies or task in tasks or shape in shapes or counts[shape]>=3 or r['id'] in keys:
                    continue
                keys.add(r['id'])
                counts[shape]+=1
                tasks.add(task)
                bodies.add(body)
                print(json.dumps(r),file=out)
                if len(keys)==16000:
                    break
            except (ValueError, SyntaxError, TypeError, RecursionError, AttributeError, IndexError):
                continue
    print(len(keys),len(counts))


def vet(d):
    worker = sandbox()
    data=d/'data'
    c=codec(data)
    for src in [data/'exercises.jsonl',d/'selected.jsonl']:
        group=rows(src)
        scores=grade(worker,[(r['sig']+'\n'+r['body'],r['tests']) for r in group])
        print(src,Counter(s[0] for s in scores),flush=True)
        # Only project-authored reference programs can be rechecked for a host scheduling delay.
        if src.name=='exercises.jsonl':
            for i, (tag, _) in enumerate(scores):
                if tag=='TimeoutError':
                    r=group[i]
                    scores[i],=grade(worker,[(r['sig']+'\n'+r['body'],r['tests'])])
                    print('Rechecked reference',r['id'],scores[i],flush=True)
        passed=[r for r,(s,n) in zip(group,scores,strict=True) if s=='pass' and n==len(r['tests'])]
        if src.name=='exercises.jsonl':
            assert len(passed)==len(group)
    assert passed
    manifest=json.loads((data/'manifest.json').read_text())
    assert 'educational' not in manifest['stats']
    ids=set(json.loads((data/'train-names.json').read_text()))
    stat=Counter()
    with (data/'verified.jsonl').open('x') as out,(data/'external.jsonl').open('x') as enc:
        for r in passed:
            print(json.dumps(r),file=out)
            seq,p=c.pair(r)
            print(json.dumps(['educational',p,seq],separators=(',',':')),file=enc)
            ids.update(names(r['sig']))
            stat.update(rows=1,inputs=len(seq)-1,answers=len(seq)-p)
    (data/'train-names.json').write_text(json.dumps(sorted(ids)))
    manifest['stats']['educational']=stat
    manifest['educational_source']=PARQUET
    manifest['hashes'].update({n:sha(data/n) for n in ('verified.jsonl','external.jsonl','train-names.json')})
    (data/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(stat,sha(data/'manifest.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['select','vet'])
    p.add_argument('root',type=Path)
    a=p.parse_args()
    (select if a.mode=='select' else vet)(a.root)
