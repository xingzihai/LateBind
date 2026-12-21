"""Supplement V2 speed.py on CUDA. No candidate execution or training."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median
import sys

import torch

V2 = Path(__file__).resolve().parents[1] / "LateBind-Coder-V2"
sys.path.insert(0, str(V2))
from dataset import Codec, rows
from infer import check, load, prefill
from speed import fixed, select_active

KINDS = ("late", "transformer")


def wave_report(raw):
    pairs = defaultdict(dict)
    latency = defaultdict(list)
    for row in raw:
        key = row['n'], row['rep']
        pairs[key][row['name']] = row
        latency[row['n'], row['name']].extend(row['wave']['latencies'])
    identical = total = 0
    for (n, _), pair in pairs.items():
        a, b = [pair[k] for k in KINDS]
        assert a['prompt_ids'] == b['prompt_ids'] and len(a['prompt_ids']) == n
        identical += sum(x == y for x, y in zip(a['wave']['bodies'], b['wave']['bodies'], strict=True))
        total += n
    return dict(identical=identical, total=total,
                p99_ms={f'{n}/{k}': sorted(t)[math.ceil(.99 * len(t)) - 1]
                        for (n, k), t in latency.items()})


@torch.inference_mode()
def correctness(model, codec):
    errors = [check(model, rows('dev')[:2])]
    tail = [2] + codec.enc('def solve(nums):') + [3]
    x = torch.randint(5, 2444, (3, 2048), device='cuda')
    x[:, 0] = 1
    x[:, -len(tail)-1:-1] = torch.tensor(tail, device='cuda')
    ref = model(x)
    first, state = prefill(model, x[:, :-1])
    errors.append((first - ref[:, -2]).abs().max().item())
    # Compact a batch, swap order and compare to the original independent paths.
    keep = [2, 0]
    select_active(state, keep)
    step = model.stream(x[keep, -1], state)
    errors.append((step - ref[keep, -1]).abs().max().item())
    for i, j in enumerate(keep):
        one, cache = prefill(model, x[j:j+1, :-1])
        single = model.stream(x[j:j+1, -1], cache)
        errors.append((single - step[i]).abs().max().item())
        assert one.argmax().item() == first[j].argmax().item()
        assert single.argmax().item() == step[i].argmax().item()
    if not all(math.isfinite(e) and e < .002 for e in errors):
        raise ValueError(errors)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='R0 directory with weights/ and measure/times.json')
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(2702)
    torch.backends.cuda.matmul.allow_tf32 = False
    codec = Codec()
    nets = {k: load(k, args.root / 'weights' / (k+'.pt'), 'cuda') for k in KINDS}
    report = {'wave': wave_report(json.loads((args.root / 'measure/times.json').read_text())),
              'max_errors': {k: correctness(m, codec) for k, m in nets.items()}, 'probes': {}}
    print(report, flush=True)
    tail = [2] + codec.enc('def solve(nums):') + [3]
    motif = codec.enc('Return the sum of squares for elements of nums that are positive. ')
    for n, length in [(n, 26) for n in (1, 8, 32, 128)] + [(1, t) for t in (128, 512, 1024, 2000)]:
        ids = [1] + (motif * length)[:length-len(tail)-1] + tail
        x = torch.tensor([ids] * n, device='cuda')
        runs = {k: [] for k in KINDS}
        for rep in range(-2, 6):
            for k in (KINDS if rep % 2 == 0 else KINDS[::-1]):
                torch.cuda.reset_peak_memory_stats()
                baseline = torch.cuda.memory_allocated()
                r = fixed(nets[k], x, 48)
                r['peak_MiB'] = torch.cuda.max_memory_allocated() / 2**20
                r['extra_MiB'] = r['peak_MiB'] - baseline / 2**20
                if rep >= 0:
                    runs[k].append(r)
        report['probes'][f'{n}x{length}'] = runs
        print(n, length, {k: [round(median(r[t] for r in v), 3)
                               for t in ['prefill_ms', 'tps', 'peak_MiB', 'extra_MiB']]
                          for k, v in runs.items()}, flush=True)
    with (args.root / 'lengths.json').open('x') as f:
        json.dump(report, f, indent=2)


if __name__ == '__main__':
    main()
