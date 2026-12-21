"""Private held-out suite. Run from workspace root with the published R1 pack."""
import ast
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
sys.path.insert(0, 'LateBind-Coder-V3')
from prepare_r1 import V2, archived, structure, normalize, digest, encode, Codec
from harness import check

root = Path(__file__).resolve().parent
pack = Path('runs/r1-v1')
c = Codec(json.loads((pack/'control/vocab.json').read_text()))
old = [json.loads(s) for path in [*sorted((pack/'candidate').glob('*.jsonl')),pack/'dev-r1.jsonl']
       for s in path.read_text().splitlines()] + archived()[0]
shapes = {structure(r['body']) for r in old}
tasks = {normalize(r['task']) for r in old}
def grams(s):
    w = re.findall(r'[a-z]+|[0-9]+',s.lower())
    return set(zip(w,w[1:],w[2:]))
allgrams = [grams(t) for t in tasks]
rng = random.Random(894239)
samples = [[], [0], [-1], [1], [1,1], [2,2,2], [0,-1,0], [8,0,-5,8,8],
           list(range(-15,16)), list(range(18,-14,-1)), [4,4,4,5,-6,7,-8,0,0,0]]
while len(samples) < 32:
    samples.append([rng.randint(-14,14) for _ in range(rng.randint(8,35))])
rows, signatures = [], set()
def add(family, task, expr, oracle, mutant, var="nums"):
    t = normalize(task)
    assert t not in tasks
    gs = grams(task)
    overlap = max(len(gs & g)/len(gs | g) for g in allgrams)
    assert overlap < .35, (family,overlap)
    key = 'H%02d' % (len(rows)+1)
    sig = f'def solve({var}):'
    body = '    return '+expr
    tree = ast.parse(sig+'\n'+body)
    check(tree)
    assert structure(body) not in shapes, (key,family)
    tests = [[repr((x,)),repr(oracle(x))] for x in samples]
    behavioral = tuple(v for _,v in tests)
    assert len(set(behavioral)) >= 3 and behavioral not in signatures
    assert any(repr(mutant(x))!=v for x,(_,v) in zip(samples,tests))
    signatures.add(behavioral)
    tasks.add(t)
    row = dict(id=key,group=family,sig=sig,task=task,body=body,tests=tests)
    ids,p = c.pair(row)
    assert len(ids)-p<=128 and len(ids)<320
    rows.append(row)
for k in range(2,10):
    add('block_tail', f'Split nums into consecutive blocks of {k} entries. Return a list of the sums of the complete blocks in order. Omit any incomplete block.',
        f'[sum(nums[i:i + {k}]) for i in range(0, len(nums) - {k-1}, {k})]',
        lambda x:[sum(x[j-k:j]) for j in range(k,len(x)+1,k)],
        lambda x:[sum(x[j:j+k]) for j in range(0,len(x),k)])
for k in range(2,10):
    add('modular_histogram',f'For each remainder from 0 through {k-1}, count how many integers in nums have that remainder modulo {k}. Return all {k} counts as a list in remainder order.',
        f'[sum(1 for x in nums if x % {k} == i) for i in range({k})]',
        lambda x:[Counter(y % k for y in x)[j] for j in range(k)],
        lambda x:[Counter(abs(y) % k for y in x)[j] for j in reversed(range(k))])
for k in range(2,10):
    add('bounded_backref',f'List the zero-based positions in nums where the value already appeared among the previous {k} entries. Use all available earlier entries near the start. Keep increasing order.',
        f'[i for i, x in enumerate(nums) if x in nums[max(0, i - {k}):i]]',
        lambda x:[i for i,y in enumerate(x) if any(x[i-j]==y for j in range(1,min(i,k)+1))],
        lambda x:[i for i,y in enumerate(x) if y in x[:i]])
for k in range(2,10):
    add('alternating_blocks',f'Divide nums into consecutive groups of {k}, keeping a final short group. Add the first group, subtract the second, and continue alternating signs by group. Return the total.',
        f'sum(x if i // {k} % 2 == 0 else -x for i, x in enumerate(nums))',
        lambda x:sum(sum(x[i:i+k])-sum(x[i+k:i+2*k]) for i in range(0,len(x),2*k)),
        lambda x:sum(x[::2])-sum(x[1::2]))
samples = ['', ' ', '_abc__xyz_', 'abc', 'a'*12, '123ABcd', 'ßAb_-a1', '01234567890', 'axYz' * 8]
while len(samples) < 32:
    samples.append(''.join(rng.choices('abcdefABC DEF_1203',k=rng.randrange(8,40))))
for k in range(2,10):
    add('field_truncation',f'Treat underscores as separators in text. Shorten each field to its last {k} characters if it is longer than {k}. Return the fields joined by underscores. Preserve every empty field.',
        f"'_'.join(x[-{k}:] for x in text.split('_'))",
        lambda x: '_'.join(v[max(0,len(v)-k):] for v in x.split('_')),
        lambda x: '_'.join(v[:k] for v in x.split('_')), 'text')
samples = [0, 1, -1, 100, -100, 987654321, -120034, 90909090, 1234567890123456789]
while len(samples) < 32:
    samples.append(rng.randint(-10**14,10**14))
for k in range(2,10):
    add('decimal_stride',f'Start from the units digit of the absolute value of n. Return the sum of the digits at offsets 0, {k}, {2*k}, and so on to the left.',
        f'sum(int(d) for d in str(abs(n))[::-{k}])',
        lambda n: sum(abs(n) // 10**j % 10 for j in range(0,len(str(abs(n))),k)),
        lambda n: sum(int(d) for d in str(abs(n))[::k]), 'n')
assert len(rows) == 48
raw=encode(rows)
with (root/'holdout-v1.jsonl').open('xb') as f:
    f.write(raw)
print('suite',len(rows),'families',len(set(r['group'] for r in rows)), 'tests',sum(len(r['tests']) for r in rows),digest(raw))
