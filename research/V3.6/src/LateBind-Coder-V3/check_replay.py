"""Check a full replay against the original FP32 run, including all intermediate states."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from compare_runs import check_arm, steps, load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original', type=Path)
    p.add_argument('replay', type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    dirs = [args.original, args.replay]
    left, right = map(steps, dirs)
    for a, b in zip(left, right, strict=True):
        for key in ['step', 'seen', 'answers', 'source', 'batch_id', 'lr', 'late', 'transformer']:
            if a[key] != b[key]:
                raise ValueError((a['step'], key, a[key], b[key]))
    baseline, replay = [check_arm(d) for d in dirs]
    assert len(left) == baseline['i']
    for key in ['i', 'seen', 'answers', 'late', 'late-opt', 'transformer', 'transformer-opt']:
        torch.testing.assert_close(baseline[key], replay[key], rtol=0, atol=0)
    for key in baseline['options'].keys() - {'code'}:
        assert baseline['options'][key] == replay['options'][key]
    assert replay['options']['cuda_graphs']
    snapshots = sorted(args.original.glob('snapshot-*.pt'))
    for path in snapshots:
        a, b = [torch.load(d/path.name, map_location='cpu', weights_only=True) for d in dirs]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    print(len(left), 'identical batches and losses for both networks,', len(snapshots),
          'identical snapshots, identical final weights and AdamW states')
    for d, rows in zip(dirs, [left, right]):
        summary = load(d, 'summary.json')
        steady = [(b['elapsed_s']-a['elapsed_s'])*1000 for a, b in zip(rows[99:],rows[100:])]
        print(d, summary['pair_seconds'], summary['pair_progress_tokens_s'], 'median ms after 100',
              median(steady), 'peak MiB', summary['process_peak_MiB'])
    print('Speedup', baseline['elapsed']/replay['elapsed'], 'buckets', right[-1]['buckets'],
          'fallback', right[-1]['fallback'])


if __name__ == '__main__':
    main()
