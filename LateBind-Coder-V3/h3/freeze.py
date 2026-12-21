"""Freeze H3 once with python3 -B runs/v34-blind/freeze.py --freeze.

Use only the frozen R1/V3.2/V3.3 inputs. Each task is an ordinary trusted function.
Its docstring supplies the prompt and its source supplies the answer. Expected
outputs come from a separately written oracle for the whole family. Only isolated
V2 workers run reference code. No archive examples or predictions are executed.
Without --freeze the audit reconstructs the suite in memory without writing.
"""
import argparse
import ast
from collections import Counter, defaultdict
from copy import deepcopy
import inspect
import itertools
import json
from pathlib import Path
import random
import re
import sys
from textwrap import dedent

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V3 = ROOT / "LateBind-Coder-V3"
R1 = ROOT / "runs/r1-v1"
V32 = ROOT / "runs/v32-100m"
sys.path.insert(0, str(V3))
from audit import V2, archived
from binding32 import codec, names
from dataset import canonical
from harness import check
from prepare_r1 import digest, encode, normalize, structure

COUNT = 32


def samples(seed, fixed, draw):
    """Use all fixed cases, then fill the suite with unique seeded cases."""
    rng = random.Random(seed)
    result = list(fixed)
    assert len(result) == len(set(map(repr, result))) <= COUNT
    while len(result) < COUNT:
        case = draw(rng)
        if case not in result:
            result.append(case)
    return result


def typed_equal(a, b):
    if type(a) is not type(b) or a != b:
        return False
    if isinstance(a, (list, tuple)):
        return all(typed_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return all(typed_equal(v, b[k]) for k, v in a.items())
    return True


def make_rows():
    c = codec(V32 / "data")
    rows, prompts, answers = [], [], []
    behaviors = set()
    for group, cls, sampler, oracle in FAMILIES:
        cases = sampler()
        functions = [fn for fn in vars(cls).values() if inspect.isfunction(fn)]
        assert len(functions) == 8 and len(cases) == COUNT
        expected = [oracle(*deepcopy(args)) for args in cases]
        columns = tuple(zip(*expected, strict=True))
        for fn, values in zip(functions, columns, strict=True):
            key = f"H3-{len(rows) + 1:03d}"
            sig = f"def solve{inspect.signature(fn)}:"
            source = dedent(inspect.getsource(fn))
            orig, = ast.parse(source).body
            body = "\n".join(source.splitlines()[orig.body[0].end_lineno:])
            tree = ast.parse(sig + "\n" + body)
            check(tree)
            rebuilt, = tree.body
            orig.name = 'solve'
            orig.body.pop(0)  # only remove the prompt docstring
            assert ast.dump(orig) == ast.dump(rebuilt) and not rebuilt.decorator_list
            assert len([n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]) == 1
            a = rebuilt.args
            assert not (a.defaults or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs)
            assert len(names(sig)) == len(a.args) > 0
            tests = []
            for args, result in zip(cases, values, strict=True):
                raw, want = repr(args), repr(result)
                assert type(args) is tuple and len(args) == len(a.args)
                inputs = ast.literal_eval(raw)
                assert typed_equal(args, inputs) and typed_equal(result, ast.literal_eval(want))
                tests.append([raw, want])
            outputs = tuple(y for _, y in tests)
            freq = Counter(outputs)
            assert len({x for x, _ in tests}) == COUNT
            assert len(freq) >= 3 or set(freq) == {"True", "False"}, key
            assert max(freq.values()) <= COUNT * .75, key
            assert outputs not in behaviors
            behaviors.add(outputs)
            row = dict(id=key, group=group, task=inspect.getdoc(fn), sig=sig, body=body, tests=tests)
            ids, p = c.pair(row)
            assert len(ids) <= 320 and len(ids) - p <= 128 and p + 128 <= 320
            assert c.decode(ids[p:-1], sig) == body and ids[-1] == 4
            for field in ('task', 'sig', 'body'):
                assert c.decode(c.encode(row[field], names(sig)), sig) == row[field]
            prompts.append(p)
            answers.append(len(ids) - p)
            rows.append(row)
    assert len(rows) == len(behaviors) == 64
    assert Counter(row["group"] for row in rows) == {f[0]: 8 for f in FAMILIES}
    distances = []
    for x, y in itertools.combinations(rows, 2):
        if x["group"] == y["group"]:
            paired = list(zip(x["tests"], y["tests"], strict=True))
            assert all(a[0] == b[0] for a, b in paired)
            distances.append(sum(a[1] != b[1] for a, b in paired))
    assert len(distances) == 224 and min(distances) >= COUNT // 4
    print("Within-family pairs, minimum distinct outcomes:", len(distances), min(distances))
    print("Maximum tokens (prompt, answer incl EOS):", max(prompts), max(answers))
    return rows


def read_checked(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Unexpected input hash for {path.name}")
    return raw


def old_rows():
    """Pin old source files, including the supersets of examples used in training."""
    p = json.loads((V3 / 'protocol.json').read_text())
    p32 = json.loads((V3 / 'protocol32.json').read_text())
    read_checked(V2 / 'harness.py', p['holdout']['harness_sha256'])
    sums = read_checked(R1 / 'SHA256SUMS', p['pack_sha256'])
    for line in sums.decode().splitlines():
        h, path = line.split()
        if path.endswith('.jsonl') and path != 'tests-r1.jsonl':
            yield from map(json.loads, read_checked(R1 / path, h).splitlines())
    yield from archived()[0]
    data = V32 / 'data'
    manifest = json.loads(read_checked(data / 'manifest.json', p32['train_manifest']))
    for file in ('exercises.jsonl', 'verified.jsonl'):
        yield from map(json.loads, read_checked(data / file, manifest['hashes'][file]).splitlines())
    known = {
        **{V32 / f'{name}.jsonl': h for name, h in p32['suite'].items()},
        ROOT / 'runs/r1-blind/holdout-v1.jsonl': p['holdout']['sha256'],
        ROOT / 'runs/r1-blind/retired-draft.jsonl': 'de234c31259e934f2e4bc1c1cb87861ac141772883e703cd47dccb1281bee423',
        V32 / 'selected.jsonl': '8704a72b2a4178614a8a11aedbd26a74c0a59d84a459fcd470c10849f97f1e49',
        V32 / 'legacy32.jsonl': 'b4ea9cab15ac21251d9b66465ba81f223d2ca454c13b51d80a22615c03e37e7d',
    }
    d33 = ROOT / 'runs/v33-100m'
    p33 = json.loads((V3 / 'protocol33.json').read_text())
    m33 = json.loads(read_checked(d33/'data/manifest.json', p33['train_manifest']))
    assert m33['hashes']['vocab.json'] == manifest['hashes']['vocab.json']
    known.update({
        ROOT / 'runs/v33-blind/holdout-v2.jsonl': '284f1a03b16379a0126a91c82cbf844a7dadf0489d918a11b8119db11fe06099',
        d33 / 'new33.jsonl': p33['suite']['new33'],
        d33 / 'extra33.jsonl': 'ad028f92c051565333442590814eea6f7f0d131a69fdf82b49fddcb3621bb6d1',
        d33 / 'candidates.jsonl': '65409562e06e838fd8f865ac3d1541f092013bef1b95cbf56060110253d8f9e4',
        d33 / 'tiny-tests.jsonl': 'a8b43d17231819e29259c104a4c0d43bfe5f2fcc5dfbdb75e669cebd8f7d2edc',
    })
    for filename in ('parts.jsonl', 'approved.jsonl', 'tiny-verified.jsonl'):
        known[d33 / 'data' / filename] = m33['hashes'][filename]
    # Match every reconstructed V3.3 rewrite against the actual packed training stream.
    from prepare33 import generated
    additions = read_checked(d33/'data/additions.jsonl', m33['hashes']['additions.jsonl'])
    words = (json.loads(line) for line in additions.splitlines())
    c = codec(data)
    count = 0
    for r in generated():
        if r["split"] == "train":
            ids, length = c.pair(r)
            assert next(words) == ["wording", length, ids]
            count += 1
        yield r
    assert count == m33["sources"]["wording"] and next(words)[0] != "wording"
    for path, h in known.items():
        yield from map(json.loads, read_checked(path, h).splitlines())


def grams(text):
    words = re.findall(r'[a-z]+|[0-9]+', text.lower())
    return set(zip(words, words[1:], words[2:]))


def audit(rows):
    """Match the V3.2 audit fingerprints and add H1's word-trigram threshold."""
    def features(r):
        return normalize(r['task']), canonical(r['body']), structure(r['body'])

    keys = ('prompt', 'canonical', 'structure')
    wanted = {k: {} for k in keys}
    indexed = defaultdict(set)
    trigrams = {}
    for r in rows:
        key = r['id']
        for field, fp in zip(keys, features(r), strict=True):
            assert fp not in wanted[field], (key, field)
            wanted[field][fp] = key
        trigrams[key] = grams(r['task'])
        for g in trigrams[key]:
            indexed[g].add(key)
    collisions = set()
    internal = max(len(a & b) / len(a | b) for a, b in itertools.combinations(trigrams.values(), 2))
    assert internal < .35, internal
    print("Largest internal word-trigram Jaccard:", internal)
    max_jaccard = 0
    bodies, tasks = set(), set()
    for r in old_rows():
        task = normalize(r['task'])
        if task not in tasks:
            tasks.add(task)
            if task in wanted['prompt']:
                collisions.add((wanted['prompt'][task], 'prompt'))
            old = grams(task)
            for key in set().union(*(indexed.get(g, ()) for g in old)):
                ratio = len(old & trigrams[key]) / len(old | trigrams[key])
                if ratio >= .35:
                    collisions.add((key, 'trigrams'))
                max_jaccard = max(max_jaccard, ratio)
        if r['body'] in bodies:
            continue
        bodies.add(r['body'])
        for field, fp in zip(keys[1:], features(r)[1:], strict=True):
            if fp in wanted[field]:
                collisions.add((wanted[field][fp], field))
    print("Distinct legacy tasks and bodies:", len(tasks), len(bodies))
    print("Largest word-trigram Jaccard vs legacy:", max_jaccard)
    assert not collisions, sorted(collisions)
    print("Overlap checks passed")


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for this audit")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true', help='Create new files without overwriting')
    opts = parser.parse_args()
    meta = json.loads((V3 / 'protocol32.json').read_text())
    data = V32 / 'data'
    manifest = json.loads(read_checked(data / 'manifest.json', meta['train_manifest']))
    read_checked(data / 'vocab.json', manifest['hashes']['vocab.json'])
    rows = make_rows()
    audit(rows)
    from grade import grade, sandbox
    grades = grade(sandbox(), [(r["sig"] + "\n" + r["body"], r["tests"]) for r in rows])
    for r, (status, count) in zip(rows, grades, strict=True):
        assert (status, count) == ("pass", COUNT), (r["id"], status, count)
    print("Isolated reference checks passed", sum(n for _, n in grades))
    raw = encode(rows)
    target = HERE / 'holdout-v3.jsonl'
    author = Path(__file__).resolve()
    checks = (f"{digest(raw)}  {target.name}\n"
              f"{digest(author.read_bytes())}  {author.name}\n").encode()
    sums = HERE / 'SHA256SUMS'
    if opts.freeze:
        if target.exists() or sums.exists():
            raise FileExistsError("H3 already frozen")
        for path, content in [(target, raw), (sums, checks)]:
            with path.open('xb') as file:
                file.write(content)
    if target.exists() or sums.exists():
        assert target.read_bytes() == raw and sums.read_bytes() == checks
        print("Frozen files verified")
    print("Families, tasks, tests:", len(FAMILIES), len(rows), sum(len(r['tests']) for r in rows))
    print(checks.decode(), end='')


class Ring:
    def forward(n, start, k):
        """Add k to start and wrap the result modulo n. Return that position."""
        return (start + k) % n

    def pairs(n, start, k):
        """On a circle numbered 0 to n minus 1, return a tuple of positions k places ahead of start and k places behind it."""
        return (start + k) % n, (start - k) % n

    def wraps(n, start, k):
        """A counter begins at start. It takes k steps of size one, wrapping to zero at n. Count the wraps."""
        return (start + k) // n

    def path(n, start, k):
        """List the next k numbers after start, adding one modulo n each time."""
        return [(start + i) % n for i in range(1, k + 1)]

    def passed(n, start, k):
        """Does a counter starting at start reach zero at least once in the next k increments modulo n? Return a boolean."""
        return start + k >= n

    def distance(n, start, k):
        """After adding k to start modulo n, return the absolute difference between the old and new numbers."""
        return abs(start - (start + k) % n)

    def total(n, start, k):
        """Starting at start, take k steps of size one modulo n. Return the sum of the positions after each step."""
        return sum((start + i) % n for i in range(1, k + 1))

    def high(n, start, k):
        """Starting with start, increase by one modulo n for k moves. Return the largest value seen, including start."""
        return min(n - 1, start + k)


def ring_oracle(n, start, k):
    x = y = start
    path = []
    for _ in range(k):
        x = 0 if x == n - 1 else x + 1
        y = n - 1 if y == 0 else y - 1
        path.append(x)
    return x, (x, y), path.count(0), path, 0 in path, max(start, x)-min(start, x), sum(path), max([start]+path)


def ring_cases():
    def draw(g):
        n = g.randint(2, 14)
        return n, g.randrange(n), g.randint(0, 2*n+1)
    return samples(5231, [(1,0,0),(1,0,1),(1,0,5),(2,0,1),(2,1,0),(2,1,1),
        (3,1,1),(3,1,2),(3,1,3),(7,0,6),(7,0,7),(9,8,4),(5,4,11),(8,2,3),(9,2,0)], draw)


class Gather:
    def take(nums, ids):
        """List the entries of nums at zero-based indices ids, in the given order, with each value doubled."""
        return [2 * nums[i] for i in ids]

    def amount(nums, ids):
        """Sum the absolute values from nums at the positions in ids. Indices start at zero and may repeat."""
        return sum(abs(nums[i]) for i in ids)

    def skip(nums, ids):
        """Remove the entries of nums at zero-based positions listed in ids. Return the remaining list in order."""
        return [x for i, x in enumerate(nums) if i not in ids]

    def separate(nums, ids):
        """Read nums at the zero-based indices in ids. Count distinct values read."""
        return len({nums[i] for i in ids})

    def backwards(nums, ids):
        """For each i in ids take the entry of nums at offset i from the right, where offset 0 means last. Return a list."""
        return [nums[-1 - i] for i in ids]

    def replace(nums, ids):
        """Replace each entry of nums whose zero-based index belongs to ids with zero. Give the new list."""
        return [0 if i in ids else x for i, x in enumerate(nums)]

    def indexed(nums, ids):
        """Make a list of pairs (i, nums[i]) for each zero-based index i in ids, keeping repeats and order."""
        return [(i, nums[i]) for i in ids]

    def select(nums, ids):
        """From the zero-based indices ids keep only those pointing to negative values of nums. Return them in order with duplicates."""
        return [i for i in ids if nums[i] < 0]


def gather_oracle(nums, ids):
    look = dict(enumerate(nums))
    selected = list(map(look.get, ids))
    left, marked = nums.copy(), nums.copy()
    for i in sorted(set(ids), reverse=True):
        left.pop(i)
        marked[i] = 0
    return ([x+x for x in selected], sum(map(abs, selected)), left, len(Counter(selected)),
            [nums[len(nums)-i-1] for i in ids], marked, list(zip(ids, selected)),
            [i for i, x in zip(ids, selected) if x < 0])


def gather_cases():
    def draw(g):
        xs = [g.randint(-6, 6) for _ in range(g.randint(2, 14))]
        return xs, g.choices(range(len(xs)), k=g.randint(1, 14))
    return samples(5232, [([],[]),([-1],[]),([2],[0]),([0],[0,0]),([-3],[0,0,0]),
        ([3,-1],[1,0]),([4,4,4],[0,2]),([8,1,0,-7],[3,1,3]),([8,-2,2],[1,2,0,1])], draw)


class Streak:
    def widths(bits):
        """Return a list of lengths of all maximal runs of ones in the binary string bits, from left to right."""
        return [len(s) for s in bits.split('0') if s]

    def biggest(bits):
        """In the binary string bits, what is the longest run length of consecutive ones? Return zero if there are no ones."""
        return max(len(s) for s in bits.split('0'))

    def starts(bits):
        """List the zero-based starting positions of groups of consecutive ones in the string bits. Include single ones."""
        return [i for i, x in enumerate(bits) if x == '1' and (i == 0 or bits[i - 1] == '0')]

    def pairs(bits):
        """Count pairs of adjacent ones in the string bits, including overlapping pairs."""
        return sum(max(0, len(s) - 1) for s in bits.split('0'))

    def count(bits):
        """Count the separate groups of ones in the binary string bits, including groups of length one."""
        return ('0' + bits).count('01')

    def single(bits):
        """Count isolated ones in the string bits. An isolated one has no neighboring one on either side."""
        return bits.split('0').count('1')

    def big(bits):
        """For each group of consecutive ones in the string bits, square its length and sum the squares. Return zero if empty."""
        return sum(len(s) ** 2 for s in bits.split('0'))

    def all(bits):
        """Does the string bits contain a maximal group of exactly two consecutive ones? Return a boolean."""
        return any(len(s) == 2 for s in bits.split('0'))


def streak_oracle(bits):
    start, lengths = [], []
    for i, ch in enumerate(bits):
        if ch != '1':
            continue
        if not i or bits[i-1] != '1':
            start.append(i)
            lengths.append(0)
        lengths[-1] += 1
    return (lengths, max(lengths, default=0), start, bits.count('1')-len(lengths), len(start),
            sum(x == 1 for x in lengths), sum(x*x for x in lengths), 2 in lengths)


def streak_cases():
    return samples(5233, [(s,) for s in ('','1','0','00','11','111','010','101','10101','001110',
        '111111','1011011','1110001111','0001000','0101010')], lambda g: (''.join(g.choices('01', k=g.randint(6, 30))),))


class Boxes:
    def edges(x, y, z):
        """Find the total length of all twelve edges of a box with side lengths x, y and z."""
        return 4 * (x + y + z)

    def areas(x, y, z):
        """Return the three face areas of a rectangular box as a tuple, using dimension pairs (x, y), (y, z), (z, x) in order."""
        return x * y, y * z, z * x

    def biggest(x, y, z):
        """A box measures x by y by z. Return the area of its largest face."""
        return max(x * y, x * z, y * z)

    def open(x, y, z):
        """Find the surface area of an open box with base x by y and height z. Include the bottom and four sides."""
        return x * y + 2 * z * (x + y)

    def equal(x, y, z):
        """Does a rectangular box with dimensions x, y, z have a square face? Return a boolean."""
        return x == y or x == z or y == z

    def diagonals(x, y, z):
        """Return the squared length of the diagonal across a rectangular box of width x, depth y and height z."""
        return x * x + y * y + z * z

    def cubes(x, y, z):
        """Cut the largest possible cube from a box measuring x by y by z, with edges parallel. Return the volume left."""
        return x * y * z - min(x, y, z) ** 3

    def shell(x, y, z):
        """A solid block of unit cubes has dimensions x by y by z. Count cubes touching at least one outside face."""
        return x * y * z - max(x - 2, 0) * max(y - 2, 0) * max(z - 2, 0)


def box_oracle(x, y, z):
    sides = (x, y, z)
    areas = tuple(a*b for a, b in zip(sides, (y,z,x)))
    cells = list(itertools.product(*(range(k) for k in sides)))
    remains = sum(max(p) >= min(sides) for p in cells)
    outside = sum(any(i == 0 or i+1 == n for i,n in zip(p,sides)) for p in cells)
    return (sum(sides*4), areas, max(areas), 2*sum(areas)-areas[0], len(set(sides)) < 3,
            sum(i**2 for i in sides), remains, outside)


def box_cases():
    return samples(5234, [(1,1,1),(1,2,3),(3,2,1),(1,1,9),(2,1,2),(1,6,6),(3,3,3),
        (2,2,2),(4,3,5),(7,3,7),(4,4,6),(8,1,6)], lambda g: tuple(g.randint(1,9) for _ in range(3)))


class Center:
    def shift(nums, center):
        """Subtract center from each entry of nums. Return the list of absolute values of the results."""
        return [abs(x - center) for x in nums]

    def energy(nums, center):
        """Return the sum of squared differences between each value in nums and center."""
        return sum((x - center) ** 2 for x in nums)

    def mirrored(nums, center):
        """Reflect each number in nums around center by subtracting it from twice center. Return a list in original order."""
        return [2 * center - x for x in nums]

    def above(nums, center):
        """For each value of nums above center, add the excess over center to a total. Return the total."""
        return sum(x - center for x in nums if x > center)

    def count(nums, center):
        """Count entries of nums above center and subtract the number below center."""
        return sum(x > center for x in nums) - sum(x < center for x in nums)

    def closest(nums, center):
        """Return the smallest absolute distance from center to an entry of nums, or -1 for an empty list."""
        return min((abs(x - center) for x in nums), default=-1)

    def distinct(nums, center):
        """List the distinct distances of entries in nums from center in increasing order. Use absolute differences."""
        return sorted({abs(x - center) for x in nums})

    def polarity(nums, center):
        """Return a list giving -1 below center, 0 at center and 1 above center for each item of nums in order."""
        return [1 if x > center else -1 if x < center else 0 for x in nums]


def center_oracle(nums, center):
    dist, reflected, signs = [], [], []
    for x in nums:
        dist.append(max(center,x)-min(center,x))
        reflected.append(center + (center-x))
        signs.append((x > center) - (x < center))
    return (dist, sum(v*v for v in dist), reflected, sum(max(0,x-center) for x in nums),
            sum(signs), min(dist) if dist else -1, sorted(Counter(dist)), signs)


def center_cases():
    return samples(5235, [([],0),([0],0),([-2],1),([2],-1),([1,2,3],2),([0,0,0],3),([-4,1,6],1),
        ([-3,-2,-2],-2),([4,4,4,4],4),([2,-2,2,-2],0)],
        lambda g: ([g.randint(-9,9) for _ in range(g.randint(2,15))], g.randint(-8,8)))


class Strings:
    def join(words, sep):
        """Read the list words backwards and append sep after each entry, including the last. Return one string."""
        return ''.join(w + sep for w in reversed(words))

    def flip(words, sep):
        """Reverse each string of words individually and join the results with sep in original order."""
        return sep.join(w[::-1] for w in words)

    def total(words, sep):
        """Return the length of the string made by joining all entries of words with sep."""
        return len(sep.join(words))

    def empty(words, sep):
        """Discard empty strings in words and join the rest using sep. Keep the original order."""
        return sep.join(w for w in words if w)

    def upper(words, sep):
        """Convert each entry of words to uppercase. Join the results using sep unchanged."""
        return sep.join(w.upper() for w in words)

    def sorted_unique(words, sep):
        """Sort the distinct strings in words in Python order and join them with sep."""
        return sep.join(sorted(set(words)))

    def lengths(words, sep):
        """Convert the lengths of the strings in words to decimal strings and join them with sep in order."""
        return sep.join(str(len(w)) for w in words)

    def halves(words, sep):
        """Return each string in words followed by sep and a second copy of that string. Give a list in order."""
        return [w + sep + w for w in words]


def string_oracle(words, sep):
    def glue(values):
        result = ''
        for i, item in enumerate(values):
            if i:
                result += sep
            result += item
        return result
    return (glue(words[::-1]) + (sep if words else ''), glue([''.join(reversed(s)) for s in words]),
            sum(map(len,words)) + max(len(words)-1,0)*len(sep),
            glue(filter(bool,words)), glue(map(str.upper,words)), glue(sorted(Counter(words))),
            glue(map(str,map(len,words))), [glue([w,w]) for w in words])


def string_cases():
    return samples(5236, [([],''),([],'|'),([''],'-'),(['','',''],'/'),(['aa','b','aa'],''),
        (['ab','c',''],'x'),(['z','Z','z',''],'::'),(['.','.','.'],'.'),(['hi','Hi','!'],' xx '),
        (['longlonglong','a',' '],'0')], lambda g: (g.choices(['','Z','ab','ok','A','1','so','x!',' '],
        k=g.randint(3,10)), g.choice(['','-',',','a','Xy',' + '])))


class Walk:
    def offset(path):
        """Read path as unit moves R right, L left, U up and D down. Return the net displacement as a tuple (right, up)."""
        return path.count('R') - path.count('L'), path.count('U') - path.count('D')

    def horizontal(path):
        """In the move string path over R, L, U, D, count all horizontal moves R or L."""
        return path.count('R') + path.count('L')

    def position(path):
        """In path, U adds one to height and D subtracts one. Other letters do nothing. Return the final height starting at zero."""
        return path.count('U') - path.count('D')

    def filter(path):
        """Keep only the left and right moves L and R in path. Return a string in input order."""
        return ''.join(x for x in path if x in 'LR')

    def balanced(path):
        """Return True if path has as many U moves as D moves and as many L moves as R moves."""
        return path.count('U') == path.count('D') and path.count('L') == path.count('R')

    def cost(path):
        """Each R or L move costs one and each U or D move costs two. Return the total cost of path."""
        return len(path) + path.count('U') + path.count('D')

    def distance(path):
        """Unit moves in path are U up, D down, R right and L left. Sum the absolute horizontal and vertical displacements."""
        return abs(path.count('R') - path.count('L')) + abs(path.count('U') - path.count('D'))

    def reverse(path):
        """Retrace path in reverse order, swapping R with L and U with D. Give the return trip as a string."""
        return ''.join({'U':'D','D':'U','R':'L','L':'R'}[x] for x in reversed(path))


def walk_oracle(path):
    x = y = 0
    h, back = '', ''
    for ch in path:
        dx,dy = {'L':(-1,0),'R':(1,0),'U':(0,1),'D':(0,-1)}[ch]
        x += dx
        y += dy
        if dx:
            h += ch
        back = 'RLDU'['LRUD'.index(ch)] + back
    return (x,y), len(h), y, h, (x,y)==(0,0), 2*len(path)-len(h), abs(x)+abs(y), back


def walk_cases():
    return samples(5237, [(s,) for s in ('','U','L','D','R','LR','DU','UDRL','ULLDRR',
        'UDUD','LRLR','RRRR','DDD','RULD','DDRUUL','UULLDDRR','LRDUUD','LRRRDD')],
        lambda g: (''.join(g.choices('LURD', k=g.randint(3,22))),))


class Sequence:
    def terms(first, step, n):
        """Start at first and add step each time. List n terms including the starting number."""
        return [first + step * i for i in range(n)]

    def last(first, step, n):
        """An arithmetic sequence with n terms starts at first and changes by step each time. Return its last term."""
        return first + (n - 1) * step

    def total(first, step, n):
        """Sum n consecutive terms of an arithmetic progression starting at first with common difference step."""
        return sum(first + i * step for i in range(n))

    def low(first, step, n):
        """Starting at first, add step repeatedly to make n numbers including first. Return the smallest number. The step can be negative."""
        return min(first, first + (n - 1) * step)

    def even(first, step, n):
        """Count even values among n terms starting with first and adding step between terms. Count repeats."""
        return sum(1 for i in range(n) if (first + i * step) % 2 == 0)

    def ends(first, step, n):
        """Return the sum of the two endpoints of a sequence of n terms starting at first with increment step. For one term count it twice."""
        return 2 * first + (n - 1) * step

    def middle(first, step, n):
        """Build n terms by starting at first and adding step. Return the middle entry, choosing the earlier one for even n."""
        return first + (n - 1) // 2 * step

    def zero(first, step, n):
        """Does a progression of n terms starting at first with signed step include zero? Return a boolean."""
        return any(first + i * step == 0 for i in range(n))


def sequence_oracle(first, step, n):
    terms = [first]
    while len(terms) < n:
        terms.append(terms[-1] + step)
    return (terms, terms[-1], sum(terms), min(terms), len([x for x in terms if not x % 2]),
            terms[0]+terms[-1], terms[:(n+1)//2][-1], 0 in terms)


def sequence_cases():
    return samples(5238, [(0,0,1),(1,0,1),(-1,1,1),(2,-1,2),(2,-1,3),(0,5,3),(5,0,4),
        (-8,2,5),(-9,2,6),(0,-1,4),(-3,1,8),(12,-3,7),(3,-1,7),(6,-2,4),(0,0,9)],
        lambda g: (g.randint(-10,10), g.randint(-6,6), g.randint(1,20)))


FAMILIES = [
    ("ring_counter", Ring, ring_cases, ring_oracle),
    ("indexed_gather", Gather, gather_cases, gather_oracle),
    ("binary_runs", Streak, streak_cases, streak_oracle),
    ("box_geometry", Boxes, box_cases, box_oracle),
    ("center_deviation", Center, center_cases, center_oracle),
    ("join_strings", Strings, string_cases, string_oracle),
    ("walk", Walk, walk_cases, walk_oracle),
    ("progression", Sequence, sequence_cases, sequence_oracle),
]


if __name__ == '__main__':
    main()
