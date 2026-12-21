"""V3.2 data. Verified algebra, composition and two-input exercises, split before naming."""
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
import operator
from pathlib import Path
import random

from binding32 import codec, names
from audit import archived
from dataset import canonical
from prepare_r1 import structure, normalize

OPS = [('sum', '+', operator.add), ('product','*',operator.mul),
       ('difference','-', operator.sub), ('absolute difference', 'abs',lambda a,b: abs(a-b))]
TERMS = [('list', 'Return these results as a list in index order.'),
         ('sum', 'Return the total of these results, or zero if no pairs exist.'),
         ('max', 'Return the largest result or zero if there are no pairs.'),
         ('min', 'Return the smallest result or zero if there are no pairs.')]


def make_cases(seed, inputs, fn):
    rng = random.Random(seed)
    tests = []
    for n in [0, 1, 2, 3, 6, 10, 17, 23, 31, 40, 48, 55]:
        x = [rng.randrange(-10, 11) for _ in range(n)]
        y = [rng.randrange(-10, 11) for _ in range(n+(-2 if n%2 else 3))]
        arg = (x,y) if inputs == 2 else (x,)
        tests.append([repr(arg), repr(fn(*arg))])
    return tests


def reduce_values(mode, vals):
    if mode == 'list':
        return vals
    if mode == 'sum':
        return sum(vals)
    return (max if mode == 'max' else min)(vals, default=0)


def finish(mode, expr):
    if mode == 'list':
        return '['+expr+']'
    if mode == 'sum':
        return 'sum('+expr+')'
    return mode+'(('+expr+'), default=0)'


def exercises():
    # Distinct streams at an offset and self-mirror. No single-stream lag in training.
    for (verb, sym, fn), (mode, last), shift, rev in product(OPS, TERMS, range(0,17), (False,True)):
        key = f'pair-{verb}-{mode}-{shift}-{rev}'
        x,y = ('left','right') if not rev else ('right','left')
        index = 'i' if shift == 0 else f'i + {shift}'
        task = f'For each index i where both entries exist, compute the {verb} of {x}[i] and {y}[{index}]. {last}'
        term = 'abs(a - b)' if sym == 'abs' else f'a {sym} b'
        other = y if not shift else f'{y}[{shift}:]'
        body = finish(mode, f'{term} for a, b in zip({x}, {other})')
        def oracle(left, right):
            u,v = (right,left) if rev else (left,right)
            return reduce_values(mode, [fn(u[i],v[i+shift]) for i in range(min(len(u),len(v)-shift))])
        yield key, 'left, right', task, body, make_cases(key, 2, oracle)
    for (verb, sym, fn), (mode, last) in product(OPS, TERMS):
        key = f'mirror-{verb}-{mode}'
        task = f'For each index i where both entries exist, compute the {verb} of arr[i] and arr[-1 - i]. {last}'
        term = 'abs(a - b)' if sym == 'abs' else f'a {sym} b'
        body = finish(mode, f'{term} for a, b in zip(arr, arr[::-1])')
        yield key, 'arr', task, body, make_cases(key, 1, lambda x: reduce_values(
            mode, [fn(x[i], x[len(x)-i-1]) for i in range(len(x))]))
    for (mode,_), start, step, amount, rule in product(TERMS, range(8), range(1,9), range(2,10),
                                                     ['abs', 'square', 'positive', 'remainder']):
        key = f'stride-{mode}-{start}-{step}-{amount}-{rule}'
        words, term, operation = {
            'abs': (f'add {amount} to the absolute value', f'abs(x) + {amount}',lambda x: abs(x)+amount),
            'square': (f'square it and subtract {amount}', f'x * x - {amount}',lambda x:x*x-amount),
            'positive': (f'take the larger of it and {amount}', f'max(x, {amount})', lambda x:max(x,amount)),
            'remainder': (f'take the remainder modulo {amount}', f'x % {amount}',lambda x:x%amount)
        }[rule]
        end = {'list':'Return the new list.', 'sum':'Return the sum.',
               'max':'Return the maximum or zero if empty.', 'min':'Return the minimum or zero if empty.'}[mode]
        task = f'Take every {step} elements of arr starting at index {start}. For each, {words}. {end}'
        body = finish(mode, f'{term} for x in arr[{start}::{step}]')
        def stride(x):
            return reduce_values(mode, [operation(x[i]) for i in range(len(x))
                                       if i >= start and (i-start)%step == 0])
        yield key, 'arr', task, body, make_cases(key,1,stride)


def rows(p):
    return list(map(json.loads, p.read_text().splitlines()))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make(out):
    data = Path('runs/r1-v1')
    base = data/'candidate/train.jsonl'
    assert sha(base) == '460ac87da95008208ed6e4bb0d69243c3ce43508e2b7d31f307ad4689d67be77'
    assert sha(out/'vocab.json') == '8add83bc60dd0005ff014d2ca72d0a7d90620f78618efeef18579fdf92a2388e'
    c = codec(out)
    dev = rows(data/'dev-r1.jsonl')
    reserved = dev + archived()[0] + [r for split in ('dev', 'test') for r in rows(data/f'candidate/{split}.jsonl')]
    forbidden = {canonical(r['body']) for r in reserved}
    tasks = {normalize(r['task']) for r in reserved}
    held = {structure(r['body']) for r in dev if r['split'] in ('family','composition')}
    extra = []
    for key, args, task, body, tests in exercises():
        r = dict(id=key, group='pairs' if not key.startswith('stride-') else 'strides',
                 sig=f'def solve({args}):', task=task, body='    return '+body, tests=tests)
        assert canonical(r['body']) not in forbidden and normalize(task) not in tasks
        assert structure(r['body']) not in held
        extra.append(r)
    assert len({r['id'] for r in extra}) == len(extra)
    report = defaultdict(Counter)
    inputs = rows(base)
    ids = set()
    with (out/'batches.jsonl').open('x') as f:
        for r in inputs+extra:
            group = r['group']
            source = {'oci':'oci','mbpp-train':'mbpp','pairs':'pairs','strides':'strides'}.get(group,'mix')
            args = names(r['sig'])
            ids.update(args)
            for field in ('task','sig','body'):
                assert c.decode(c.encode(r[field],args),r['sig']) == r[field], r['id']
            seq, p = c.pair(r)
            assert seq.count(3)==1 and seq.count(2)==1 and seq[-1]==4 and len(seq) <= 385
            assert c.decode(seq[p:-1], r['sig'])==r['body']
            print(json.dumps([source,p,seq],separators=(',',':')),file=f)
            report[source].update(rows=1,inputs=len(seq)-1,answers=len(seq)-p)
    (out/'exercises.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in extra))
    (out/'train-names.json').write_text(json.dumps(sorted(ids)))
    hashes = {name:sha(out/name) for name in ['vocab.json','batches.jsonl','exercises.jsonl','train-names.json']}
    summary = dict(hashes=hashes, source=sha(base), stats=report)
    (out/'manifest.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=='__main__':
    import sys
    make(Path(sys.argv[1]))
