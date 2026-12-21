"""Small compositional Python exercises with independently calculated expected values."""
from collections import Counter
from itertools import product
import random


def cases(j,a,b):
    # Each body is an inert string. Expectations use a second implementation.
    for n in (0,1,2,3,6,9,14,18,27,32):
        rng=random.Random(f'compose-{j}-{a}-{b}-{n}')
        x=[rng.randrange(-7,9) for _ in range(n)]
        y=[rng.randrange(-7,9) for _ in range(n//2+1)]
        pair=(x,y)
        args=(x,)
        if j==0:
            out=[x[i]+b for i in range(n) if i>=a and x[i]!=x[i-a]]
        if j==1:
            out=[x.count(k) for k in range(-a,b+1)]
        if j==2:
            out=[v for i,v in enumerate(x) if x.index(v)==i and v<=a and x.count(v)>=b]
        if j==3:
            out=sum((v+b)*int(v%a==0) for v in x[:n//2])
        if j==4:
            args=pair
            out=[v*b for v in x[a:] if v not in set(y)]
        if j==5:
            args=pair
            out=sum(abs(x[i]+b-y[i]) for i in range(min(n,len(y))) if x[i]>-a)
        if j==6:
            args=pair
            out=[v+a for i,v in enumerate(x) if i<len(y) and v+y[i]>=b]
        if j==7:
            out=[]
            for i,v in enumerate(x):
                if v>=a:
                    out.append(v*b)
                else:
                    out.append(v)
        if j==8:
            s=''.join(rng.choices('abAz1Z 7xy3',k=n))
            args=(s,)
            out=''.join(ch.upper() for i,ch in enumerate(s) if i>=a and (i-a)%b==0)
        if j==9:
            s=''.join(rng.choices('abAz1Z 7xy3',k=n))
            args=(s,)
            out=[i+b for i,ch in enumerate(s) if i>=a and ch in '0123456789']
        if j==10:
            out={v:c+b for v,c in Counter(x).items() if c>=a}
        if j==11:
            args=pair
            out=sorted({i+b for i in x if i in y and i<a})
        if j==12:
            out=[sum(x[k] for k in range(i-a,i)) for i in range(a,n+1) if (i-a)%b==0]
        if j==13:
            out=[]
            for i in range(a,n):
                if min(x[i-a:i+1])==x[i]:
                    out.append(i*b)
        if j==14:
            args=pair
            out=len({i for i in x if i not in y and -a<=i<=b})
        if j==15:
            out=all(v>=-b for i,v in enumerate(x) if i%a==0)
        yield [repr(args),repr(out)]


def examples():
    for a,b in product(range(2,11),range(1,9)):
        texts=[
            (f'Add {b} to every item of nums that differs from the one {a} places earlier. Skip the first {a} items and return the results in order.',
             f'[nums[i] + {b} for i in range({a}, len(nums)) if nums[i] != nums[i - {a}]]'),
            (f'For each integer from -{a} through {b}, list its frequency in nums in increasing integer order.',
             f'[sum(x == i for x in nums) for i in range(-{a}, {b+1})]'),
            (f'List distinct values no bigger than {a} that occur at least {b} times in nums in order of first appearance.',
             f'[x for i, x in enumerate(nums) if x <= {a} and x not in nums[:i] and nums.count(x) >= {b}]'),
            (f'Take the first half of nums rounding down its length. Add {b} to each multiple of {a} in that half and sum the results.',
             f'sum(x + {b} for x in nums[:len(nums) // 2] if x % {a} == 0)'),
            (f'Skip the first {a} entries of left. List the others that are absent from right in original order, multiplying each by {b}.',
             f'[x * {b} for x in left[{a}:] if x not in right]'),
            (f'For matching positions of left and right where the left value exceeds -{a}, add {b} to that value. Return the sum of absolute differences with the right values at those positions.',
             f'sum(abs(x + {b} - y) for x, y in zip(left, right) if x > -{a})'),
            (f'At each position common to left and right with sum at least {b}, take the left item plus {a}. Return a list in order.',
             f'[x + {a} for x, y in zip(left, right) if x + y >= {b}]'),
            (f'Keep nums in order and multiply only the entries at least {a} by {b}. Return the entire new list.',
             f'[x * {b} if x >= {a} else x for x in nums]'),
            (f'From zero-based index {a} of text, take every {b}th character starting there and return the uppercase substring.',
             f'text[{a}::{b}].upper()'),
            (f'List digit positions in text at or after zero-based index {a}. Shift all these indices by adding {b}.',
             f'[i + {b} for i in range({a}, len(text)) if text[i].isdigit()]'),
            (f'Return a dictionary mapping each number found at least {a} times in nums to its frequency plus {b}.',
             f'{{x: nums.count(x) + {b} for x in set(nums) if nums.count(x) >= {a}}}'),
            (f'Take the distinct values shared by left and right that are below {a}. Add {b} to each and return them sorted.',
             f'sorted(x + {b} for x in set(left).intersection(right) if x < {a})'),
            (f'Return the sums of all full windows of width {a} in nums, starting at zero and advancing by {b} positions.',
             f'[sum(nums[i:i + {a}]) for i in range(0, len(nums) - {a-1}, {b})]'),
            (f'For each item of nums with at least {a} predecessors that is at most each of the last {a} items before it, list its zero-based index times {b}.',
             f'[i * {b} for i in range({a}, len(nums)) if nums[i] <= min(nums[i - {a}:i])]'),
            (f'Count distinct integers in left but absent from right that are between -{a} and {b} inclusive.',
             f'len([x for x in set(left) - set(right) if -{a} <= x <= {b}])'),
            (f'Return whether all elements of nums at indices divisible by {a} are at least -{b}. Indices start at zero.',
             f'all(x >= -{b} for x in nums[::{a}])')]
        for j,(task,expr) in enumerate(texts):
            if j in (2,10) and (b>4 if j==2 else a>4):
                continue
            sig='left, right' if j in (4,5,6,11,14) else 'text' if j in (8,9) else 'nums'
            tests=list(cases(j,a,b))
            if len({t[1] for t in tests})<2:
                continue
            yield dict(id=f'compose-{j}-{a}-{b}',task=task,group='compose',sig=f'def solve({sig}):',
                       body='    return '+expr,tests=tests)

