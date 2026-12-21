"""Generate H2 in place with python3 -B runs/v33-blind/freeze.py.

Use only the frozen R1/V3.2 inputs. Each task is an ordinary trusted function.
Its docstring supplies the prompt and its source supplies the answer. Expected
outputs come from a separately written oracle for the whole family. No string
or archived example is ever run. The default is an audit without writing.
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


class Runs:
    def concat(x, n, y, m):
        """Return a list of n copies of x followed by m copies of y."""
        return [x] * n + [y] * m

    def total(x, n, y, m):
        """Find the sum of n copies of x and m copies of y."""
        return n * x + m * y

    def distinct(x, n, y, m):
        """How many distinct values occur if x appears n times and y appears m times? Either count can be zero."""
        return len(set([x] * n + [y] * m))

    def squares(x, n, y, m):
        """A list has n entries equal to x and m others equal to y. Return the sum of the squares of all entries."""
        return n * x * x + m * y * y

    def changes(x, n, y, m):
        """Return True if neighboring entries ever differ when x is repeated n times and then y is repeated m times. Counts may be zero."""
        return n > 0 and m > 0 and x != y

    def balance(x, n, y, m):
        """Start with n copies of x, then m copies of y. Return the list left after removing one copy from each group until one group is empty."""
        return [x] * max(0, n - m) + [y] * max(0, m - n)

    def alternating(x, n, y, m):
        """Alternate n copies of x and m copies of y, starting with x. Append any remaining copies. Return a list."""
        return [x, y] * min(n, m) + [x] * max(n - m, 0) + [y] * max(m - n, 0)

    def weighted(x, n, y, m):
        """In a list of n copies of x then m copies of y, multiply each entry by its position starting at 1. Return the sum."""
        return sum(i * v for i, v in enumerate([x] * n + [y] * m, 1))


def run_oracle(x, n, y, m):
    row = [x if i < n else y for i in range(n + m)]
    woven = []
    for i in range(max(m, n)):
        if i < n:
            woven.append(x)
        if i < m:
            woven.append(y)
    unmatched = row[min(n, m):len(row) - min(n, m)]
    return (row, sum(row), len(Counter(row)), sum(t ** 2 for t in row),
            any(a != b for a, b in zip(row, row[1:])), unmatched, woven,
            x * n * (n + 1) // 2 + y * m * (2 * n + m + 1) // 2)


def run_inputs():
    return samples(4101, [
        (5, 0, 7, 0), (0, 0, 1, 1), (4, 1, 0, 0), (-1, 0, -1, 6),
        (2, 4, 3, 0), (7, 1, 7, 1), (3, 2, 3, 4), (3, 5, -2, 5),
        (0, 1, 1, 6), (1, 6, 0, 1), (-4, 4, 2, 8), (-9, 9, -8, 3),
        (2, 1, -7, 1), (0, 3, 0, 3), (1, 2, -1, 2), (8, 5, 11, 2)
    ], lambda g: (g.randint(-12, 12), g.randrange(12), g.randint(-12, 12), g.randrange(12)))


class Ranks:
    def kth(nums, k):
        """Sort nums in increasing order. Return the entries at rank k from the start and from the end as a tuple. Count from 1."""
        return sorted(nums)[k - 1], sorted(nums)[-k]

    def largest(nums, k):
        """Remove one largest entry of nums. List up to k largest remaining entries in descending order, including duplicates."""
        return sorted(nums, reverse=True)[1:k + 1]

    def sum_low(nums, k):
        """Give the sum of the k smallest entries of nums. Count duplicates."""
        return sum(sorted(nums)[:k])

    def trim(nums, k):
        """Sort nums in increasing order and drop k entries from each end. Return the remaining list or an empty list if the cuts overlap."""
        return sorted(nums)[k:-k]

    def width(nums, k):
        """Among the k largest entries of nums, return the largest minus the smallest. Count repeated entries."""
        return max(nums) - sorted(nums)[-k]

    def tails(nums, k):
        """Sort nums in increasing order. Return the sum of the last k entries minus the sum of the first k. Allow overlap."""
        return sum(sorted(nums)[-k:]) - sum(sorted(nums)[:k])

    def unique(nums, k):
        """Take the first k entries of nums after sorting in increasing order. How many different numbers are in that group?"""
        return len(set(sorted(nums)[:k]))

    def ties(nums, k):
        """Keep the k largest entries of nums plus all ties for last place. Return a list in original order."""
        return [x for x in nums if x >= sorted(nums)[-k]]


def rank_oracle(nums, k):
    # Extract one minimum at a time. The selection includes tied entries.
    remaining = nums.copy()
    ranks = []
    while remaining:
        x = min(remaining)
        ranks.append(x)
        remaining.remove(x)
    low, high, middle = [], [], []
    for i, x in enumerate(ranks):
        if i < k:
            low.append(x)
        if i >= len(nums) - k:
            high.insert(0, x)
        if k <= i < len(nums) - k:
            middle.append(x)
    keep = [x for x in nums if sum(y > x for y in nums) < k]
    leaders = ranks.copy()
    leaders.pop()
    next_best = [leaders.pop() for _ in range(min(k, len(leaders)))]
    return ((low[-1], high[-1]), next_best, sum(low), middle, max(high) - min(high),
            sum(a - b for a, b in zip(high, low)), len(Counter(low)), keep)


def rank_inputs():
    def draw(g):
        n = g.randint(3, 23)
        return [g.randint(-5, 6) for _ in range(n)], g.randint(1, n)
    return samples(4102, [
        ([0], 1), ([-7], 1), ([1, 2], 2), ([4, -1], 1), ([2, 2, 2], 2),
        ([4, 1, 4, 4], 1), ([-1, -7, -2, -2, -1], 2), ([3, 2, 1, 4], 2),
        ([0, 1, 0, 1, 1], 3), ([7, 7, 2, 3, 7, 7], 2), ([4, 2, 3, 1, 5], 1),
        ([6, 1, 6, 3, 6, 1, 8], 7), ([2, -1, 4, 3, 3, 3, 7, 0, 7], 3),
        (list(range(-10, 12)), 8), (list(range(11, -11, -1)), 4)
    ], draw)


class Cuts:
    def cross(left, right, k):
        """Return a list made of the first k items of left followed by all but the first k items of right."""
        return left[:k] + right[k:]

    def insert(left, right, k):
        """Drop the first k items of right. Insert the rest after the first k entries of left. Return a list."""
        return left[:k] + right[k:] + left[k:]

    def heads(left, right, k):
        """Take the first k entries from each list, right first and then left. Return them as one list."""
        return right[:k] + left[:k]

    def check(left, right, k):
        """Return True if the first k entries of left match the first k entries of right in order."""
        return left[:k] == right[:k]

    def cost(left, right, k):
        """Add the first k numbers of left and subtract all numbers of right after its first k entries. Return the total."""
        return sum(left[:k]) - sum(right[k:])

    def swap(left, right, k):
        """Swap the parts after the first k elements of left and right. Return the two new lists as a tuple, left first."""
        return left[:k] + right[k:], right[:k] + left[k:]

    def folded(left, right, k):
        """Reverse the first k entries of right and insert just those entries after the first k items of left. Return a list."""
        return left[:k] + right[:k][::-1] + left[k:]

    def common(left, right, k):
        """Drop the first k entries from each of left and right. Count the distinct values still in both lists."""
        return len(set(left[k:]) & set(right[k:]))


def cut_oracle(left, right, k):
    def split(row):
        head, tail = [], []
        for i, x in enumerate(row):
            (head if i < k else tail).append(x)
        return head, tail
    a, b = split(left)
    c, d = split(right)
    joined, folded = left.copy(), left.copy()
    for x in reversed(d):
        joined.insert(k, x)
    for x in c:
        folded.insert(k, x)
    return (a + d, joined, c + a, all(left[i] == right[i] for i in range(k)),
            sum(a + [-x for x in d]), (a + d, c + b), folded,
            len(Counter(x for x in b if x in d)))


def cut_inputs():
    def draw(g):
        left = [g.randrange(-3, 5) for _ in range(g.randint(2, 15))]
        right = [g.randrange(-3, 5) for _ in range(g.randint(2, 15))]
        k = g.randint(1, min(len(left), len(right)))
        if g.random() < .3:
            right[:k] = left[:k]
        return left, right, k
    return samples(4103, [
        ([], [], 0), ([1], [], 0), ([], [-1], 0), ([2], [2], 1),
        ([0, 1], [1, 0], 0), ([-1, 0], [-1, 0, 4], 2), ([8, 1], [7, 1], 2),
        ([1, 2, 3], [1, 2, 8, 3], 2), ([6, 0, 6], [6, 0, 0], 1),
        ([4, 4, 4, 4], [4, 4, 4], 1), ([3, 2, 1], [1], 1),
        ([2, -3, 4, 4, 7], [3, 2, 4, 7, 7, 4], 2), ([0, 8, 2, 6], [1, 8, 2, 6], 3)
    ], draw)


class Products:
    def add(left, right):
        """Return a flat list of all pair sums, taking each entry of left in order and adding each entry of right in order."""
        return [x + y for x in left for y in right]

    def matching(left, right):
        """List all matching index pairs (i, j) where left[i] equals right[j]. Use zero-based indices and sort by i then j."""
        return [(i, j) for i, x in enumerate(left) for j, y in enumerate(right) if x == y]

    def closest(left, right):
        """Find the smallest absolute difference between an entry of left and an entry of right. Return zero if either list is empty."""
        return min((abs(x - y) for x in left for y in right), default=0)

    def total(left, right):
        """Multiply each entry of left by every entry of right. Return the sum of all these products."""
        return sum(x * y for x in left for y in right)

    def smaller(left, right):
        """How many ways can you pick one item from left and one from right so the first is smaller? Count repeated entries separately."""
        return sum(1 for x in left for y in right if x < y)

    def distinct(left, right):
        """Subtract each entry of right from each entry of left. Return a sorted list of all distinct differences."""
        return sorted({x - y for x in left for y in right})

    def cancel(left, right):
        """Return True if some number from left and some number from right add up to zero."""
        return any(x + y == 0 for x in left for y in right)

    def table(left, right):
        """Build a multiplication table with one row per entry of left and one column per entry of right. Return a list of lists in input order."""
        return [[x * y for y in right] for x in left]


def product_oracle(left, right):
    totals, pairs, diffs = [], [], []
    mult = [[] for _ in left]
    for i, j in itertools.product(range(len(left)), range(len(right))):
        a, b = left[i], right[j]
        totals.append(a + b)
        if a == b:
            pairs.append((i, j))
        diffs.append(a - b)
        mult[i].append(a * b)
    return (totals, pairs, min(map(abs, diffs)) if diffs else 0,
            sum(left) * sum(right), sum(v < 0 for v in diffs),
            sorted(Counter(diffs)), bool(set(left).intersection(-v for v in right)), mult)


def product_inputs():
    return samples(4104, [
        ([], []), ([], [1]), ([0], []), ([1, 2, 1], []), ([0], [0]), ([7], [-7]),
        ([-1, 2], [0, 5, -3]), ([3, 3], [3, 3, 3]), ([5, 3], [3, 5]),
        ([7, 4], [9, 6, 8]), ([1, 3], [1, -1, -3]), ([-6, -2], [-4, -4]),
        ([-1, 0, 0, 4], [0, 1]), ([3, 0, 3], [-4, 3, -2, -3])
    ], lambda g: tuple([g.randint(-8, 8) for _ in range(g.randint(1, 8))] for _ in range(2)))


class Catalog:
    def order(prices, cart):
        """Return a list of prices for the items in cart, in order. Use the dictionary prices and write zero for unknown items."""
        return [prices.get(x, 0) for x in cart]

    def total(prices, cart):
        """Use the dictionary prices to find the total price of cart. Count repeats and ignore missing keys."""
        return sum(prices.get(x, 0) for x in cart)

    def missing(prices, cart):
        """List the zero-based positions of items in cart that have no key in the dictionary prices. Keep input order."""
        return [i for i, x in enumerate(cart) if x not in prices]

    def free(prices, cart):
        """List the distinct items in cart with price zero in the dictionary prices. Sort the result and ignore unknown items."""
        return sorted({x for x in cart if prices.get(x) == 0})

    def unused(prices, cart):
        """Return a sorted list of keys in the dictionary prices that are absent from cart."""
        return sorted(set(prices) - set(cart))

    def cheapest(prices, cart):
        """Return the lowest price in the dictionary prices among items in cart. Ignore missing keys and return -1 if none are known."""
        return min((prices[x] for x in cart if x in prices), default=-1)

    def detail(prices, cart):
        """For each known item in cart, return its total cost including repeats. Give a dictionary from item to cost using prices and skip unknown items."""
        return {x: prices[x] * cart.count(x) for x in prices if x in cart}

    def largest(prices, cart):
        """Find the most expensive items of cart using the dictionary prices. Skip unknown items. Return all ties in cart order with repeats, or an empty list."""
        known = [x for x in cart if x in prices]
        return [x for x in known if prices[x] == max(prices[y] for y in known)]


def catalog_oracle(prices, cart):
    costs, missing, amounts, found = [], [], {}, []
    for i, item in enumerate(cart):
        if item not in prices:
            missing.append(i)
            costs.append(0)
            continue
        costs.append(prices[item])
        found.append((item, prices[item]))
        amounts[item] = amounts.get(item, 0) + prices[item]
    ranked = sorted(found, key=lambda pair: pair[1])
    expensive = [x for x, value in found if value == ranked[-1][1]]
    free = sorted(item for item, price in prices.items() if price == 0 and item in amounts)
    return (costs, sum(amounts.values()), missing, free,
            sorted(k for k in prices if k not in amounts),
            ranked[0][1] if ranked else -1, amounts, expensive)


def catalog_inputs():
    def draw(g):
        codes = g.sample(list('abcdef'), g.randint(2, 6))
        prices = {s: g.randrange(5) for s in codes}
        return prices, g.choices('abcdefg', k=g.randint(3, 15))
    return samples(4105, [
        ({}, []), ({'a': 1}, []), ({}, ['a', 'b', 'a']), ({'a': 3}, ['a']),
        ({'b': 0}, ['b', 'c', 'b']), ({'a': 6, 'b': 3}, ['c', 'd', 'c']),
        ({'z': 3, 'a': 3}, ['a', 'z', 'a']), ({'x': 1, 'A': 2}, ['X', 'a', 'A']),
        ({'x': 7, 'y': 0, 'z': 8}, ['x', 'y', 'x', 'y']),
        ({'z': 8, 'x': 7, 'a': 1, 'b': 0}, ['b', 'y', 'b', 'z']),
        ({'tag': 1, 'apple': 3, 'pear': 3}, ['pear', 'pear', 'tag', 'apple', 'pear']),
        ({'': 5, 'aa': 0, 'a': 5}, ['aa', 'a', '', 'a', 'aa', 'ab'])
    ], draw)


class Grid:
    def center(grid, r, c):
        """Return the number in row r and column c of grid, counting both from zero."""
        return grid[r][c]

    def remove(grid, r, c):
        """Return row r of grid as a list without the item at column c. Indices start at zero."""
        return grid[r][:c] + grid[r][c + 1:]

    def above(grid, r, c):
        """List the entries of column c strictly above row r of grid, nearest first. Use zero-based indices."""
        return [row[c] for row in reversed(grid[:r])]

    def sums(grid, r, c):
        """Give a tuple of the sum of row r and the sum of column c in grid. Use zero-based indices."""
        return sum(grid[r]), sum(row[c] for row in grid)

    def cross(grid, r, c):
        """Sum all numbers in row r or column c of grid, counting their intersection once. Indices start at zero."""
        return sum(grid[r]) + sum(row[c] for row in grid) - grid[r][c]

    def patch(grid, r, c):
        """Return the top left rectangle of grid through row r and column c inclusive as a list of lists. Count from zero."""
        return [row[:c + 1] for row in grid[:r + 1]]

    def region(grid, r, c):
        """In grid, return the sum of all entries with row index at least r and column index at least c. Use zero-based indices."""
        return sum(sum(row[c:]) for row in grid[r:])

    def best(grid, r, c):
        """Return the largest number found in row r or column c of grid. Rows and columns are numbered from zero."""
        return max(max(grid[r]), max(row[c] for row in grid))


def grid_oracle(grid, r, c):
    row, col, both, corner, above = [], [], [], [], []
    region = 0
    for i, line in enumerate(grid):
        if i <= r:
            corner.append([])
        for j, v in enumerate(line):
            if i == r:
                row.append(v)
            if j == c:
                col.append(v)
                if i < r:
                    above.insert(0, v)
            if i == r or j == c:
                both.append(v)
            if i <= r and j <= c:
                corner[-1].append(v)
            if i >= r and j >= c:
                region += v
    sums = sum(row), sum(col)
    value = row.pop(c)
    return value, row, above, sums, sum(both), corner, region, max(both)


def grid_inputs():
    def draw(g):
        h, w = g.randint(2, 8), g.randint(2, 7)
        return [[g.randint(-9, 9) for _ in range(w)] for _ in range(h)], g.randrange(h), g.randrange(w)
    sample = [[5, -2, 3], [-7, 8, 0], [1, -9, 6], [10, 4, -5]]
    return samples(4106, [
        ([[0]], 0, 0), ([[-2]], 0, 0), ([[3, 4, 3, 2]], 0, 3), ([[2], [-1], [3]], 2, 0),
        ([[-3, -4], [-2, -2]], 0, 1), ([[1, 1], [1, 1]], 1, 0),
        (sample, 0, 0), (sample, 3, 2), (sample, 0, 2), (sample, 3, 0), (sample, 1, 1), (sample, 2, 1)
    ], draw)


class Edges:
    def wrap(text, mark):
        """Append the reverse of text to text, then add the character mark at both ends. Return the new string."""
        return mark + text + text[::-1] + mark

    def clean(text, mark):
        """Remove all copies of the character mark from both ends of text. Return the result."""
        return text.strip(mark)

    def leading(text, mark):
        """Count the copies of the character mark at the very start of text."""
        return len(text) - len(text.lstrip(mark))

    def both(text, mark):
        """Does text start and end with the character mark? Return a boolean. A single matching character counts."""
        return text.startswith(mark) and text.endswith(mark)

    def tidy(text, mark):
        """Strip the character mark from both ends of text, then add one copy at each end. Return the resulting string."""
        return mark + text.strip(mark) + mark

    def interior(text, mark):
        """After discarding all copies of the character mark at the two ends of text, how many copies remain inside?"""
        return text.strip(mark).count(mark)

    def unbox(text, mark):
        """If text has at least two characters and both ends equal the character mark, remove exactly its first and last characters. Otherwise return text."""
        return text[1:-1] if len(text) >= 2 and text[0] == text[-1] == mark else text

    def counts(text, mark):
        """Count leading and trailing copies of the character mark in text separately. Give a tuple in that order. Counts may overlap."""
        return len(text) - len(text.lstrip(mark)), len(text) - len(text.rstrip(mark))


def edge_oracle(text, mark):
    n = len(text)
    pos = [i for i, x in enumerate(text) if x != mark]
    left = min(pos, default=n)
    right = n - 1 - max(pos, default=-1)
    inside = ''.join(x for i, x in enumerate(text) if left <= i < n - right)
    framed = min(left, right) > 0
    once = ''.join(x for i, x in enumerate(text) if 0 < i < n - 1) if framed and n > 1 else text
    half = mark + text
    return (half + ''.join(reversed(half)), inside, left, framed,
            ''.join([mark, inside, mark]), len(inside) - len(pos), once, (left, right))


def edge_inputs():
    def draw(g):
        mark = g.choice('aA! ')
        mid = ''.join(g.choices('xaA! 0', k=g.randint(2, 15)))
        return mark * g.randrange(4) + mid + mark * g.randrange(4), mark
    return samples(4107, [
        ('', '#'), ('a', 'a'), ('b', 'a'), ('aa', 'a'), ('abc', 'x'), ('aaaa', 'a'),
        ('aaA', 'a'), ('baaa', 'a'), ('#x#', '#'), ('..a...b.', '.'),
        ('  a b  ', ' '), ('00101000', '0'), ('!?!?', '!'), ('AbAba', 'A'),
        ('--a-b-c---', '-'), ('A A A', ' '), ('a..a..a', '.')
    ], draw)


class Spans:
    def overlap(a, b, c, d):
        """Return True if the inclusive integer intervals [a, b] and [c, d] share at least one number."""
        return max(a, c) <= min(b, d)

    def outer(a, b, c, d):
        """Give the smallest interval covering both [a, b] and [c, d]. Return its endpoints as an ordered pair (low, high)."""
        return min(a, c), max(b, d)

    def size(a, b, c, d):
        """Count the integers in both [a, b] and [c, d], including endpoints."""
        return max(0, min(b, d) - max(a, c) + 1)

    def gap(a, b, c, d):
        """How many integers lie strictly between the intervals [a, b] and [c, d]? Return zero if they touch or overlap."""
        return max(0, c - b - 1, a - d - 1)

    def nested(a, b, c, d):
        """Return True when one of the intervals [a, b] and [c, d] contains the other. Equal intervals count."""
        return a <= c and d <= b or c <= a and b <= d

    def shared(a, b, c, d):
        """List the integers shared by [a, b] and [c, d] in increasing order. Both intervals include their endpoints."""
        return list(range(max(a, c), min(b, d) + 1))

    def one(a, b, c, d):
        """Count integers belonging to exactly one of the inclusive intervals [a, b] and [c, d]."""
        return len(set(range(a, b + 1)) ^ set(range(c, d + 1)))

    def total(a, b, c, d):
        """Sum the integers that lie in both inclusive intervals [a, b] and [c, d]. Use zero for an empty intersection."""
        return sum(range(max(a, c), min(b, d) + 1))


def span_oracle(a, b, c, d):
    x, y = set(range(a, b + 1)), set(range(c, d + 1))
    union, common = x | y, x & y
    lo, hi = min(union), max(union)
    gap = len([v for v in range(lo, hi + 1) if v not in union])
    return (bool(common), (lo, hi), len(common), gap, x <= y or y <= x,
            sorted(common), len(union) - len(common), sum(common))


def span_inputs():
    def draw(g):
        return tuple(sorted(g.choices(range(-12, 13), k=2)) + sorted(g.choices(range(-12, 13), k=2)))
    return samples(4108, [
        (0, 0, 0, 0), (1, 1, 2, 2), (4, 4, -1, -1), (3, 8, 2, 3),
        (-6, -3, -3, -1), (-4, 8, -4, 8), (0, 3, 1, 2), (1, 2, 0, 3),
        (-4, -2, -6, -3), (-3, 8, 8, 8), (-6, 0, -6, 2), (1, 10, 6, 10),
        (9, 17, -7, 0), (-10, -6, 0, 3), (0, 0, -2, 2), (-2, 3, 0, 5),
        (-3, -1, 1, 8), (6, 8, 1, 2), (-4, 2, 9, 10), (11, 15, 2, 6)
    ], draw)


FAMILIES = [
    ("two_runs", Runs, run_inputs, run_oracle),
    ("rank_cut", Ranks, rank_inputs, rank_oracle),
    ("list_splice", Cuts, cut_inputs, cut_oracle),
    ("cartesian", Products, product_inputs, product_oracle),
    ("catalog", Catalog, catalog_inputs, catalog_oracle),
    ("grid_query", Grid, grid_inputs, grid_oracle),
    ("edge_marker", Edges, edge_inputs, edge_oracle),
    ("intervals", Spans, span_inputs, span_oracle),
]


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
            key = f"H2-{len(rows) + 1:03d}"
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
                got = fn(*inputs)  # trusted local callable, no dynamic source execution
                assert typed_equal(got, result) and typed_equal(inputs, args), key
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
    raw = encode(rows)
    target = HERE / 'holdout-v2.jsonl'
    author = Path(__file__).resolve()
    checks = (f"{digest(raw)}  {target.name}\n"
              f"{digest(author.read_bytes())}  {author.name}\n").encode()
    sums = HERE / 'SHA256SUMS'
    if opts.freeze:
        if target.exists() or sums.exists():
            raise FileExistsError("H2 already frozen")
        for path, content in [(target, raw), (sums, checks)]:
            with path.open('xb') as file:
                file.write(content)
    if target.exists() or sums.exists():
        assert target.read_bytes() == raw and sums.read_bytes() == checks
        print("Frozen files verified")
    print("Families, tasks, tests:", len(FAMILIES), len(rows), sum(len(r['tests']) for r in rows))
    print(checks.decode(), end='')


if __name__ == '__main__':
    main()
