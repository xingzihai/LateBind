"""Paired V3.3 corpus. No H2 access. All rewrite labels derive from the training split."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import random
import sys

from binding32 import codec,names
from dataset import canonical
from prepare32 import rows,sha
from prepare_r1 import normalize
from tasks import partition,variants
from grade import grade,sandbox

OLD=Path('runs/v32-100m')


def wording(t,name):
    verb='at least' if t.inclusive else 'greater than'
    cond=f'{verb} {t.bound}'+(f' and not divisible by {t.divisor}' if t.divisor else '')
    alt=f'{"greater than or equal to" if t.inclusive else "strictly above"} {t.bound}'
    if t.divisor:
        alt+=f' and not multiples of {t.divisor}'
    action=f'values {t.op} {t.amount}'
    op=f'add {t.amount} to each' if t.op=='plus' else f'multiply each by {t.amount}'
    output='a list' if t.reduce=='list' else 'the sum'
    end='Return them as a list.' if t.reduce=='list' else 'Return their sum.'
    return [
        f'Keep only elements from {name} that are {cond}. Return {output} of {action}.',
        f'Select entries of {name} that are {cond}. Give {output} of {action}.',
        f'Give {output} of {action} for the entries of {name} that are {cond}.',
        f'Take the entries of {name} that are {cond}, then {op}. {end}',
        f'For each element of {name} that is {cond}, {op}. {end}',
        f'From {name}, select numbers that are {alt}. Then {op}. {end}',
        f'Find {output} of {action} using only numbers in {name} that are {alt}.',
        f'Use {name}. Keep the numbers that are {cond}. Give {output} of {action}.',
        # Independent combinations of vocabulary and ordering, development only.
        f'Use only entries of {name} that are {cond}. Give {output} of {action}.',
        f'Start with {name}. Select numbers that are {alt}, then {op}. {end}',
        f'I need {output} of {action}. Choose those entries of {name} that are {cond}.']


def generated():
    bank,iid,_=partition()
    for i,t in enumerate(bank):
        r=next(variants(t))
        for style,text in enumerate(wording(t,r['name'])[:8]):
            yield dict(r,task=text,style=style,group='wording',split='train')
    for t in iid:
        r=next(variants(t))
        for j,text in enumerate(wording(t,r['name'])[8:]):
            yield dict(r,task=text,style=8+j,split=('new-short','new-prose','new-reverse')[j],tests=t.tests())


def primitives():
    # Compose basic slice, arithmetic, accumulation and sorting operations.
    for style in range(6):
        for a in range(2,14):
            for b in range(1,11):
                key=f'parts-{style}-{a}-{b}'
                tests=[]
                for n in [0,1,2,4,7,10,17,24,33,42]:
                    rng=random.Random(f'{key}-{n}')
                    xs=[rng.randint(-16,19) for _ in range(n)]
                    if style==0:
                        sentence=f'For each x in nums, count it if x is larger than {a} or smaller than -{b}.'
                        expr=f'sum(1 for x in nums if x > {a} or x < -{b})'
                        answer=len(xs)-len([x for x in xs if -b<=x<=a])
                    elif style==1:
                        sentence=f'Take the smallest {a} distinct values in nums. Add {b} to each and return them in ascending order.'
                        expr=f'[x + {b} for x in sorted(set(nums))[:{a}]]'
                        answer=sorted({x+b for x in xs})[:a]
                    elif style==2:
                        sentence=f'For each multiple of {a} in nums return its index plus {b}. Preserve the original order.'
                        expr=f'[i + {b} for i, x in enumerate(nums) if x % {a} == 0]'
                        answer=[k+b for k in range(n) if xs[k]%a==0]
                    elif style==3:
                        sentence=f'Return the difference between the sum of the first {a} elements and the sum of the last {b} elements of nums.'
                        expr=f'sum(nums[:{a}]) - sum(nums[-{b}:])'
                        answer=sum(x*((i<a)-(i>=n-b)) for i,x in enumerate(xs))
                    elif style==4:
                        sentence=f'Return every {a}th element of the reversed list nums, starting at its index {b}.'
                        expr=f'nums[::-1][{b}::{a}]'
                        answer=[xs[k] for k in range(n-1-b,-1,-a)]
                    else:
                        sentence=f'Return a list with the sum of nums up to and including index i for each i starting at {b} with step {a}.'
                        expr=f'[sum(nums[:i + 1]) for i in range({b}, len(nums), {a})]'
                        v=0
                        answer=[]
                        for i,x in enumerate(xs):
                            v+=x
                            if i>=b and (i-b)%a==0:
                                answer.append(v)
                    tests.append([repr((xs,)),repr(answer)])
                yield dict(id=key,group='parts',task=sentence,sig='def solve(nums):',body='    return '+expr,tests=tests)


def prepare(d):
    base=d/'data'
    c=codec(base)
    old=json.loads((OLD/'data/manifest.json').read_text())
    assert sha(OLD/'data/manifest.json')=='eac8749ad34a6f1bb631354e140c875a8dd0902562ee863e64236d7e23ed45ef'
    for f in ['batches.jsonl','external.jsonl','vocab.json']:
        assert old['hashes'][f]==sha(base/f)
    def store(path,items):
        with path.open('x') as out:
            for r in items:
                print(json.dumps(r),file=out)
    allwords=list(generated())
    fresh=[r for r in allwords if r['split']!='train']
    assert len(fresh)==96
    store(d/'new33.jsonl',fresh)
    for suite in ('dev32','reg32','legacy32','traffic32','h1'):
        (d/(suite+'.jsonl')).write_bytes((OLD/(suite+'.jsonl')).read_bytes())
    withheld=fresh+[r for suite in ('dev32','reg32','legacy32','traffic32','h1') for r in rows(d/(suite+'.jsonl'))]
    tasks={normalize(r['task']) for r in withheld}
    # 'two'/'swap' are intentionally trained algorithms from V3.2 with renamed parameters.
    forbidden={canonical(r['body']) for r in withheld}
    parts=[r for r in primitives() if canonical(r['body']) not in forbidden]
    store(base/'parts.jsonl',parts)
    orig={r['id'] for r in rows(Path('runs/r1-v1/candidate/train.jsonl'))}
    additions=[r for r in allwords if r['split']=='train']
    assert len(additions)==33344 and all(r['id'] in orig for r in additions)
    additions+=parts+rows(base/'approved.jsonl')+rows(base/'tiny-verified.jsonl')
    assert all(normalize(r['task']) not in tasks for r in additions)
    assert not {canonical(body) for body in {r['body'] for r in additions}} & forbidden
    stats=defaultdict(Counter)
    sigs=set(json.loads((OLD/'data/train-names.json').read_text()))
    held_names={name for r in withheld if r.get('split') in ('fresh','two','swap','traffic') for name in names(r['sig'])}
    with (base/'additions.jsonl').open('x') as out:
        for r in additions:
            sigs.update(names(r['sig']))
            ids,p=c.pair(r)
            assert len(ids)<=320 and len(ids)-p<=128 and c.decode(ids[p:-1],r['sig'])==r['body']
            k=r['group']
            src='newdata' if k in ('spp','bigcode','tiny') else k
            stats[src].update(rows=1,inputs=len(ids)-1,answers=len(ids)-p)
            print(json.dumps([src,p,ids],separators=(',',':')),file=out)
    assert not sigs&held_names
    manifest=dict(stats={**old['stats'],**stats},parent=sha(OLD/'data/manifest.json'),
                  sources=Counter(r['group'] for r in additions),hashes={f.name:sha(f) for f in sorted(base.iterdir()) if f.is_file()})
    (base/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(stats,manifest['sources'],sha(base/'manifest.json'),sha(d/'new33.jsonl'),flush=True)


def verify(d):
    cmd=sandbox()
    group=rows(d/'data/parts.jsonl')+rows(d/'new33.jsonl')
    scores=grade(cmd,[(r['sig']+'\n'+r['body'],r['tests']) for r in group])
    for (reason,n),r in zip(scores,group,strict=True):
        if reason=='TimeoutError':
            (reason,n),=grade(cmd,[(r['sig']+'\n'+r['body'],r['tests'])])
        if reason!='pass' or n!=len(r['tests']):
            raise RuntimeError((r['id'],reason,n))
    print('Verified',len(group),sum(len(r['tests']) for r in group))


if __name__=='__main__':
    (prepare if sys.argv[1]=='make' else verify)(Path(sys.argv[2]))
