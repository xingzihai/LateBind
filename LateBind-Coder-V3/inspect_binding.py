"""Post-run diagnostics. Timing on synthetic prompts and disabling all nine reads."""
import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
from statistics import median

import torch

from compare_speed import network
from pair import V2, verify
from dataset import Codec
from infer import greedy
from speed import fixed


def lengths(nets, codec):
    tail = [2] + codec.enc('def solve(nums):') + [3]
    motif = codec.enc('Return the sum of squares for elements of nums that are positive. ')
    results = {}
    for n in [128, 512, 1024, 2000]:
        ids = [1] + (motif*n)[:n-len(tail)-1] + tail
        x = torch.tensor([ids], device='cuda')
        runs = results[n] = {k: [] for k in nets}
        for rep, order in enumerate([tuple(nets), tuple(reversed(nets)), *permutations(nets)]):
            for k in order:
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                r = fixed(nets[k], x, 48)
                r['extra_MiB'] = (torch.cuda.max_memory_allocated()-base) / 2**20
                if rep >= 2:
                    runs[k].append(r)
        print(n, {k: round(median(r['prefill_ms'] for r in v), 3) for k, v in runs.items()})
    return results


def disable_read(net, codec, folder, out):
    # Keep the original paired Transformer comparator, regenerate only LateBind.
    source, = folder.glob('snapshot-*.jsonl')
    rows = [json.loads(s) for s in source.read_text().splitlines()]
    buckets = defaultdict(list)
    for r in rows:
        buckets[len(codec.prompt(r))].append(r)
    for bucket in buckets.values():
        for i in range(0, len(bucket), 32):
            group = bucket[i:i+32]
            values = greedy(net, [codec.prompt(r) for r in group], limit=128, disable=True)
            for r, (ids, eos) in zip(group, values, strict=True):
                r['late'] = dict(code=r['sig']+'\n'+codec.dec(ids), tokens=len(ids), eos=eos,
                                 disabled=True)
    out.mkdir(exist_ok=False)
    (out/source.name).write_text(''.join(json.dumps(r)+'\n' for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--data', type=Path, default=V2.parent/'runs/r1-v1')
    a = p.parse_args()
    verify(a.data/'control')
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    c = Codec(json.loads((a.data/'control/vocab.json').read_text()))
    nets = {name: network(a.root/folder, kind, 'cuda') for name, folder, kind in
            [('late30', 'candidate', 'late'), ('span31', 'span', 'late'),
             ('transformer', 'candidate', 'transformer')]}
    with (a.root/'long.json').open('x') as f:
        json.dump(lengths(nets, c), f, indent=2)
    for k, arm in [('late30', 'candidate'), ('span31', 'span')]:
        disable_read(nets[k], c, a.root/(arm+'-dev'), a.root/(arm+'-off'))


if __name__ == '__main__':
    main()
