"""Verify that the V3.1 structural ablation uses the same data and Transformer."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def load(folder, name):
    return json.loads((folder/name).read_text())


def check_arm(folder):
    settings, summary = [load(folder, f+'.json') for f in ('settings', 'summary')]
    for name, expected in summary['sha256'].items():
        with (folder/name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                raise ValueError(f'Invalid hash: {folder/name}')
    weights = torch.load(folder/'pair.pt', map_location='cpu', weights_only=True)
    if weights['options'] != settings or summary['seen'] != weights['seen']:
        raise ValueError('Checkpoint configuration mismatch')
    snap = torch.load(folder/f"snapshot-{weights['seen']}.pt", map_location='cpu', weights_only=True)
    for k in ['late', 'transformer']:
        sd = torch.load(folder/(k+'.pt'), map_location='cpu', weights_only=True)
        assert sum(t.numel() for t in sd.values()) == 7137920
        assert all(torch.isfinite(t).all() for t in sd.values())
        for obj in [weights, snap]:
            torch.testing.assert_close(obj[k], sd, rtol=0, atol=0)
    print(folder, 'verified weights, snapshots, joint checkpoint, params and hashes')
    return weights


def steps(folder):
    # A resume may leave log entries ahead of the checkpoint in the preceding file.
    seq = []
    for p in sorted(folder.glob('steps-*.jsonl'), key=lambda p: int(p.stem.split('-')[-1])):
        start = int(p.stem.split('-')[1])
        seq[start:] = list(map(json.loads, p.read_text().splitlines()))
    return seq


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    folders = [args.root/k for k in ('candidate', 'span')]
    a, b = [check_arm(f) for f in folders]
    assert a['options'].get('binding', 'tail') == 'tail' and b['options']['binding'] == 'span'
    for key in ['data_id', 'pack_id', 'tokens', 'batch_tokens', 'lr', 'precision', 'deterministic',
                'arm', 'seed', 'torch', 'cuda', 'hardware', 'params']:
        assert a['options'][key] == b['options'][key], key
    for key in ['i', 'seen', 'answers', 'transformer', 'transformer-opt']:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    left, right = map(steps, folders)
    assert len(left) == a['i']
    for x, y in zip(left, right, strict=True):
        for key in ['step', 'seen', 'answers', 'batch_id', 'source', 'lr', 'transformer']:
            assert x[key] == y[key], (key, x['step'])
    print('Identical batches, schedule, Transformer losses, weights and optimizer:', len(left))


if __name__ == '__main__':
    main()
