"""Grouped teacher-forced loss and optional greedy diagnostics. Never executes code."""
import argparse
import ast
from collections import defaultdict
import io
import json
from pathlib import Path
from statistics import mean
import zipfile

import torch
import torch.nn.functional as F

from pair import V2, kinds, sha, verify
from audit import archived
from dataset import Codec
from infer import greedy
from span import make_model


@torch.inference_mode()
def measure(net, items, codec, device, generate):
    stats = [{} for _ in items]
    pairs = [codec.pair(r) for r in items]
    order = sorted(range(len(items)), key=lambda i: len(pairs[i][0]))
    for j in range(0, len(order), 32):
        ids = order[j:j+32]
        width = max(len(pairs[i][0]) for i in ids)
        x = torch.tensor([pairs[i][0] + [0]*(width-len(pairs[i][0])) for i in ids], device=device)
        target = x[:, 1:].clone()
        for n, i in enumerate(ids):
            target[n, :pairs[i][1]-1] = 0
        logits = net(x[:, :-1])
        losses = F.cross_entropy(logits.transpose(1, 2), target, ignore_index=0, reduction='none')
        for i, value, count in zip(ids, losses.sum(1).tolist(), (target != 0).sum(1).tolist()):
            stats[i].update(nll=value, supervised=count)
    if generate:
        buckets = defaultdict(list)
        for i, (_, start) in enumerate(pairs):
            buckets[start].append(i)
        for length, indices in buckets.items():
            for j in range(0, len(indices), 32):
                ids = indices[j:j+32]
                gen = greedy(net, [pairs[i][0][:length] for i in ids], limit=128)
                for i, (tokens, eos) in zip(ids, gen, strict=True):
                    row = items[i]
                    prefix = row['sig'] + '\n'
                    answer = prefix + codec.dec(tokens)
                    try:
                        same = ast.dump(ast.parse(answer)) == ast.dump(ast.parse(prefix+row['body']))
                        parsed = True
                    except (ValueError, SyntaxError, RecursionError):
                        same = parsed = False
                    stats[i].update(code=answer, tokens=len(tokens), eos=eos, parsed=parsed,
                                    exact_ast=eos and same)
    return stats


def summarize(items, generate):
    output = {}
    for split in dict.fromkeys(r['split'] for r in items):
        group = [r for r in items if r['split'] == split]
        bases = {r['id'] for r in group}
        summary = dict(rows=len(group), bases=len(bases))
        for kind in kinds:
            g = [r[kind] for r in group]
            summary[kind] = dict(token_loss=sum(r['nll'] for r in g)/sum(r['supervised'] for r in g),
                                 mean_task_loss=mean(r['nll']/r['supervised'] for r in g))
            if generate:
                for key in ('eos', 'parsed', 'exact_ast'):
                    summary[kind][key] = sum(r[key] for r in g)
                summary[kind]['all_variants_exact'] = sum(
                    all(r[kind]['exact_ast'] for r in group if r['id'] == key) for key in bases)
        output[split] = summary
    return output


def checkpoints(args):
    if args.v2:
        folder = V2/'s4000'
        path = folder/'weights.zip'
        spec = json.loads((folder/'weights/manifest.json').read_text())
        if sha(path) != spec['sha256']:
            raise ValueError('Invalid V2 weights')
        with zipfile.ZipFile(path) as z:
            yield 'v2', {k: torch.load(io.BytesIO(z.read(k+'.pt')), map_location='cpu',
                                       weights_only=True) for k in kinds}
        return
    cfg = json.loads((args.run/'settings.json').read_text())
    if cfg.get('binding', 'tail') != 'tail' and cfg['code']['span.py'] != sha(Path(__file__).with_name('span.py')):
        raise ValueError('Binding implementation mismatch')
    done = json.loads((args.run/'summary.json').read_text())
    if (cfg['pack_id'] != sha(args.data/'SHA256SUMS') or
            cfg['data_id'] != sha(args.data/cfg['arm']/'data.sha256')):
        raise ValueError('Data package mismatch')
    paths = sorted(args.run.glob('snapshot-*.pt'), key=lambda p: int(p.stem.split('-')[1]))
    assert paths and paths[-1].name == f"snapshot-{done['seen']}.pt"
    for path in (paths[-1:] if args.final_only else paths):
        if sha(path) != done['sha256'][path.name]:
            raise ValueError('Snapshot mismatch')
        yield path.stem, torch.load(path, map_location='cpu', weights_only=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path)
    source.add_argument('--v2', action='store_true', help='use restored historical V2 weights')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--generate', action='store_true', help='also save raw greedy predictions')
    p.add_argument('--final-only', action='store_true')
    suite = p.add_mutually_exclusive_group()
    suite.add_argument('--regression', action='store_true',
                   help='use the old 96 regression tasks (A/B/C) instead of R1 dev')
    suite.add_argument('--names', type=Path, help='supplemental parameter name tests')
    args = p.parse_args()
    verify(args.data/'control')
    codec = Codec(json.loads((args.data/'control/vocab.json').read_text()))
    if args.names:
        items = [r for r in map(json.loads, args.names.read_text().splitlines())
                 if r['split'].startswith('name_')]
        if len(items) != 192:
            raise ValueError('Unexpected name probes')
    elif args.regression:
        items = [dict(r, split=r['group']) for r in archived()[0] if r['group'] in 'ABC']
        if len(items) != 96:
            raise ValueError('Unexpected regression suite')
    else:
        items = [json.loads(s) for s in (args.data/'dev-r1.jsonl').read_text().splitlines()]
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    binding = 'tail' if args.v2 else json.loads((args.run/'settings.json').read_text()).get('binding', 'tail')
    for label, ck in checkpoints(args):
        for k in kinds:
            net = make_model(k, binding)
            net.load_state_dict(ck[k], strict=True)
            stats = measure(net.to(args.device).eval(), items, codec, args.device, args.generate)
            for row, result in zip(items, stats, strict=True):
                row[k] = result
            del net
        report = summarize(items, args.generate)
        (args.out/(label+'.json')).write_text(json.dumps(report, indent=2))
        with (args.out/(label+'.jsonl')).open('w') as f:
            for row in items:
                print(json.dumps({k: v for k, v in row.items() if k != 'tests'}), file=f)
        print(label, report, flush=True)


if __name__ == '__main__':
    main()
