"""Auxiliary probes separate from the frozen dev set and the blind suite."""
from collections import Counter
import json
import random
from pathlib import Path

from prepare_r1 import Codec, encode, released
from tasks import partition, rules


def requests():
    """128 unique held-out combinations in one equal-length bucket, never used to train."""
    codec = Codec(json.loads(released()['vocab.json']))
    _, iid, combo = partition()
    available = [r for r in rules() if r.reduce == 'sum' and r.op == 'times'
                 and r.divisor and r not in combo and len(codec.prompt(r.record('nums', 0))) == 33]
    rng = random.Random(20813)
    waves = []
    for rule in rng.sample(available, 128):
        name = rng.choice(['nums', 'xs', 'items', 'data', 'values', 'numbers'])
        row = rule.record(name, 0)
        waves.append(dict(row, split='wave', tests=rule.tests()))
    assert len({r['id'] for r in waves}) == 128
    assert {len(codec.prompt(r)) for r in waves} == {33}
    return waves


def renames():
    # Six independent spellings for the same 32 tasks, not independent problems.
    _, iid, _ = partition()
    probes = []
    for name in ['seq', 'z', 'q', 'buffer', 'raw_items', 'input_vals']:
        for rule in iid:
            row = rule.record(name, 0)
            probes.append(dict(row, split='name_'+name, tests=rule.tests()))
    return probes


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    rows = requests() + renames()
    with args.out.open('xb') as f:
        f.write(encode(rows))
    print(Counter(r['split'] for r in rows))
