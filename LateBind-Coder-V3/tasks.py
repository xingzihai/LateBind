"""Original R1 exercises. All tests are constructed by trusted Python functions.
No model output, data file contents or reference strings are executed.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import random


@dataclass(frozen=True)
class Rule:
    reduce: str
    op: str
    amount: int
    bound: int
    inclusive: bool
    divisor: int

    @property
    def key(self):
        return (f'{self.reduce}-{self.op}-{self.amount}-{self.bound}-'
                f'{"ge" if self.inclusive else "gt"}-{self.divisor}')

    def result(self, values):
        selected = []
        for x in values:
            if x < self.bound or (x == self.bound and not self.inclusive):
                continue
            if self.divisor and x % self.divisor == 0:
                continue
            selected.append(x + self.amount if self.op == 'plus' else x * self.amount)
        return sum(selected) if self.reduce == 'sum' else selected

    def tests(self):
        b = self.bound
        rng = random.Random(self.key)
        inputs = [[], [b-1], [b], [b+1], [b+2], [b+3], [b+4], [b+5],
                  [b, b, b-1, b+1], [-10, 0, 1, b, 2*b, b, b+2]]
        inputs += [[rng.randrange(-20, 110) for _ in range(14)] for _ in range(6)]
        return [[repr((xs,)), repr(self.result(xs))] for xs in inputs]

    def record(self, name, style):
        action = f'values {self.op} {self.amount}'
        cond = f'{"at least" if self.inclusive else "greater than"} {self.bound}'
        sign = '>=' if self.inclusive else '>'
        condition = f'x {sign} {self.bound}'
        if self.divisor:
            cond += f' and not divisible by {self.divisor}'
            condition += f' and x % {self.divisor} != 0'
        term = f'x {"+" if self.op == "plus" else "*"} {self.amount}'
        source = f'{term} for x in {name} if {condition}'
        expr = f'sum({source})' if self.reduce == 'sum' else f'[{source}]'
        output = 'the sum' if self.reduce == 'sum' else 'a list'
        task = [f'Return {output} of {action} for elements of {name} that are {cond}.',
                f'For elements of {name} that are {cond}, return {output} of {action}.',
                f'Keep only entries of {name} that are {cond}. Give {output} of {action}.'][style]
        return dict(id='r1-'+self.key, group='r1-filter', task=task,
                    sig=f'def solve({name}):', body='    return '+expr, style=style, name=name)


def rules():
    # Equality must be observable with every divisor. Bounds never touch the
    # small thresholds from the old 96-item regression suite.
    bounds = range(17, 100, 6)
    return [Rule(*spec) for spec in product(('list', 'sum'), ('plus', 'times'),
            range(2, 17), bounds, (False, True), (0, 2, 3))]


def partition():
    # Split all name/wording variants as a unit. Withhold one complete interaction.
    all_rules = rules()
    novel = [r for r in all_rules if r.reduce == 'sum' and r.op == 'times' and r.divisor]
    pool = sorted(set(all_rules) - set(novel), key=lambda r: r.key)
    # Hold out minimal > vs >= contrasts in pairs.
    rng = random.Random(7301)
    def sample_pairs(bank):
        keys = sorted({r.key.replace('-ge-', '-gt-') for r in bank})
        chosen = set(rng.sample(keys, 16))
        return [r for r in bank if r.key.replace('-ge-', '-gt-') in chosen]
    iid, combo = sample_pairs(pool), sample_pairs(novel)
    return [r for r in pool if r not in iid], iid, combo


def variants(rule):
    names = ('nums', 'data', 'items', 'xs', 'values', 'entries', 'numbers', 'vals')
    # Same parameter names across a boundary pair. Same answer structure within each ID.
    offset = int(sha256(rule.key.replace('-ge-', '-gt-').encode()).hexdigest(), 16)
    for i in (0, 1):
        for style in (0, 1):
            yield rule.record(names[(offset + i) % len(names)], style)


def family_dev():
    # Held-out algorithm: combine elements at a fixed index separation.
    rng = random.Random(7302)
    for gap, (verb, symbol), reduction in product(range(2, 10),
            [('sum', '+'), ('product', '*')], ['list', 'sum']):
        expr = f'a {symbol} b for a, b in zip(nums, nums[{gap}:])'
        body = f'[{expr}]' if reduction == 'list' else f'sum({expr})'
        last = ('Return these results as a list in index order.' if reduction == 'list'
                else 'Return the total of these results, or zero if no pairs exist.')
        task = (f'For each index i where both entries exist, compute the {verb} of '
                f'nums[i] and nums[i + {gap}]. {last}')
        tests = []
        for n in [0, 1, gap, gap+1, gap+2, 2*gap] + list(range(10, 20)):
            xs = [rng.randrange(-9, 10) for _ in range(n)]
            vals = [(xs[i] + xs[i+gap] if symbol == '+' else xs[i] * xs[i+gap])
                    for i in range(n-gap)]
            tests.append([repr((xs,)), repr(vals if reduction == 'list' else sum(vals))])
        yield dict(id=f'lag-{gap}-{verb}-{reduction}', group='lag', task=task,
                   sig='def solve(nums):', body='    return '+body, tests=tests, split='family')


def development(iid, combo):
    for r in iid + combo:
        row = next(variants(r))
        row.update(tests=r.tests(), split='iid' if r in iid else 'composition')
        yield row
        if r in iid:
            # These are paired stress tests, not additional independent tasks.
            for name, style, change in [('held_values_q', 0, 'rename'), (row['name'], 2, 'rewrite')]:
                yield dict(r.record(name, style), tests=row['tests'], split='shift', change=change)
    yield from family_dev()
