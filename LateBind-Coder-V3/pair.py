"""FP32 R1 runner using V2's exact models, optimizer, batch stream and schedule."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

from audit import V2
sys.path.insert(0, str(V2))
from train import batches, build, kinds


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(data):
    protocol = json.loads(Path(__file__).with_name('protocol.json').read_text())
    if sha(data.parent/'SHA256SUMS') != protocol['pack_sha256']:
        raise ValueError('Unexpected R1 manifest. Verify the frozen version in protocol.json.')
    for manifest in (data.parent/'SHA256SUMS', data/'data.sha256'):
        for line in manifest.read_text().splitlines():
            expected, filename = line.split()
            if sha(manifest.parent/filename) != expected:
                raise ValueError('Data mismatch: '+filename)
    if sha(data/'vocab.json') != '8add83bc60dd0005ff014d2ca72d0a7d90620f78618efeef18579fdf92a2388e':
        raise ValueError('Expected V2 vocabulary')


def atomic(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def schedule(peak, seen, tokens):
    p = min(1, seen/tokens)
    return peak * min(1, p/.04) * (.12+.88*math.cos(math.pi/2*max(0, (p-.04)/.96))**2)


def fit(a, out):
    data = a.data.resolve() / a.arm
    verify(data)
    os.chdir(data)
    torch.set_num_threads(5)
    cuda = a.device == 'cuda'
    if a.deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        if cuda:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
    opts = dict(arm=a.arm, seed=a.seed, tokens=a.tokens, batch_tokens=2048, lr=.00065,
                interval=a.interval, precision='fp32', deterministic=a.deterministic,
                device=a.device, torch=str(torch.__version__),
                hardware=torch.cuda.get_device_name() if cuda else 'CPU', python=sys.version.split()[0],
                cuda=torch.version.cuda, params=7137920, data_id=sha(data/'data.sha256'),
                pack_id=sha(data.parent/'SHA256SUMS'),
                code={p.name: sha(p) for p in [Path(__file__).resolve(), V2/'model.py',
                                               V2/'dataset.py', V2/'train.py']})
    nets, optim = build(a.seed, a.device)
    if a.binding != 'tail':
        from span import make_model
        opts['binding'] = a.binding
        opts['code']['span.py'] = sha(Path(__file__).with_name('span.py'))
        # Use identical tensors and optimizer hyperparameters. Only slots() changes.
        late = make_model('late', a.binding).to(a.device)
        late.load_state_dict(nets['late'].state_dict(), strict=True)
        defaults = optim['late'].defaults
        optim['late'] = torch.optim.AdamW(late.parameters(), **{
            k: defaults[k] for k in ('lr', 'betas', 'weight_decay', 'fused')})
        if optim['late'].defaults != defaults:
            raise ValueError('Mismatched optimizer')
        nets['late'] = late
    if a.cuda_graphs:
        from graph_step import GraphPair
        opts['cuda_graphs'] = True
        opts['shared_workspace'] = a.shared_workspace
        opts['code']['graph_step.py'] = sha(Path(__file__).with_name('graph_step.py'))
    print(opts, flush=True)
    for net in nets.values():
        if sum(p.numel() for p in net.parameters() if p.requires_grad) != 7137920:
            raise ValueError('Trainable parameter budget changed')
    get = batches(a.seed, opts['batch_tokens'])
    i = seen = answers = 0
    elapsed = 0.0
    ck = out/'pair.pt'
    if a.resume:
        state = torch.load(ck, map_location='cpu', weights_only=True)
        if opts != state['options']:
            raise ValueError('Configuration, environment, code or data changed')
        for k in kinds:
            nets[k].load_state_dict(state[k])
            optim[k].load_state_dict(state[k+'-opt'])
        i, seen, answers, elapsed = (state[key] for key in ('i', 'seen', 'answers', 'elapsed'))
        del state
    else:
        (out/'settings.json').write_text(json.dumps(opts, indent=2))
    graphs = GraphPair(nets, optim, shared=a.shared_workspace) if a.cuda_graphs else None
    # A new segment preserves the old log if interrupted after the most recent save.
    segment = out / f'steps-{i:06}-{time.time_ns()}.jsonl'
    with segment.open('x') as log:
        while seen < a.tokens:
            start = time.perf_counter()
            source, x, y = get(i)
            before = seen
            seen += int((x != 0).sum())
            answers += int((y != -100).sum())
            batch_id = hashlib.sha256(json.dumps([x.tolist(), y.tolist()]).encode()).hexdigest()
            lr = schedule(opts['lr'], seen, a.tokens)
            row = dict(step=i+1, seen=seen, answers=answers, source=source,
                       batch_id=batch_id, lr=lr, nonpad=seen-before, padded=x.numel())
            x, y = x.to(a.device), y.to(a.device)
            order = kinds if i % 2 == 0 else kinds[::-1]
            if graphs is not None:
                row.update(graphs.step(x, y, order, lr))
                torch.cuda.synchronize()
                row.update(buckets=len(graphs.buffers), fallback=graphs.fallback)
            else:
                for k in order:
                    opt = optim[k]
                    opt.param_groups[0]['lr'] = lr
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(nets[k](x).flatten(0, 1), y.flatten())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(nets[k].parameters(), 1., error_if_nonfinite=True)
                    opt.step()
                    row[k] = loss.item()
                    if not math.isfinite(row[k]):
                        raise ValueError('Nonfinite loss')
                    if cuda:
                        torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            row['elapsed_s'] = elapsed
            print(json.dumps(row), file=log, flush=True)
            i += 1
            if i == 1 or i % 100 == 0:
                print(row, flush=True)
            snapshot = before // a.interval != seen // a.interval or seen >= a.tokens
            if snapshot or i % 250 == 0 or i == a.stop_after:
                state = dict(options=opts, i=i, seen=seen, answers=answers, elapsed=elapsed)
                for k in kinds:
                    state[k], state[k+'-opt'] = nets[k].state_dict(), optim[k].state_dict()
                if snapshot:
                    atomic(dict(seen=seen, **{k: state[k] for k in kinds}), out/f'snapshot-{seen}.pt')
                atomic(state, ck)
                if i == a.stop_after and seen < a.tokens:
                    print('Paused at', i, seen)
                    return
    for k in kinds:
        atomic(nets[k].state_dict(), out/(k+'.pt'))
    summary = dict(steps=i, seen=seen, supervised=answers, pair_seconds=elapsed,
                   pair_progress_tokens_s=seen/elapsed,
                   process_peak_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else None,
                   sha256={p.name: sha(p) for p in sorted(out.glob('*.pt'))})
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--arm', choices=['control', 'candidate'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--tokens', type=int, required=True)
    parser.add_argument('--interval', type=int, default=1000000)
    parser.add_argument('--seed', type=int, default=2702)
    parser.add_argument('--binding', choices=['tail', 'span'], default='tail')
    parser.add_argument('--cuda-graphs', action='store_true',
                        help='replay FP32 forward/backward/clip per shape, retain ordinary AdamW')
    parser.add_argument('--shared-workspace', action='store_true',
                        help='reuse temporary GPU memory across serialized recordings')
    parser.add_argument('--deterministic', action='store_true',
                        help='deterministic algorithms and math SDPA for strict replay')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, help='pause after this step for a resume check')
    a = parser.parse_args()
    if a.shared_workspace and not a.cuda_graphs:
        parser.error('--shared-workspace requires --cuda-graphs')
    if a.cuda_graphs and (a.device != 'cuda' or not a.deterministic):
        parser.error('CUDA graph training requires --device cuda --deterministic')
    if min(a.tokens, a.interval) <= 0:
        parser.error('Budget and snapshot interval must be positive')
    out = a.out.resolve()
    if not a.resume:
        out.mkdir(parents=True, exist_ok=False)
    if (out/'summary.json').exists():
        parser.error('Already finished')
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(a, out)


if __name__ == '__main__':
    main()
