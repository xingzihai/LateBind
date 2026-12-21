"""Wall-clock breakdown of a deterministic eager prefix, synchronized at stage boundaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from torch.nn import functional as F

from pair import batches, build, kinds, schedule, verify
from span import SpanModel
from compare_runs import steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--data', type=Path, default=Path('runs/r1-v1/candidate'))
    a = p.parse_args()
    root = a.root.resolve()
    verify(a.data)
    os.chdir(a.data)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(5)
    torch.use_deterministic_algorithms(True)
    for op in ('flash', 'mem_efficient', 'cudnn'):
        getattr(torch.backends.cuda, 'enable_'+op+'_sdp')(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    nets, opt = build(2702, 'cuda')
    late = SpanModel().cuda()
    late.load_state_dict(nets['late'].state_dict())
    nets['late'] = late
    opt['late'] = torch.optim.AdamW(late.parameters(), lr=.0005, betas=(.9,.95), weight_decay=.05, fused=True)
    get = batches(2702, 2048)
    ref = steps(root/'span')
    records = []
    seen = 0
    torch.cuda.synchronize()
    for i in range(112):
        start = perf_counter()
        source, x, y = get(i)
        seen += int((x != 0).sum())
        assert ref[i]["answers"] - (ref[i-1]["answers"] if i else 0) == int((y != -100).sum())
        digest = hashlib.sha256(json.dumps([x.tolist(), y.tolist()]).encode()).hexdigest()
        assert ref[i]['batch_id'] == digest and ref[i]['seen'] == seen
        lr = schedule(.00065, seen, 5000000)
        prep = perf_counter()
        x, y = x.cuda(), y.cuda()
        torch.cuda.synchronize()
        ready = perf_counter()
        rec = dict(prepare=prep-start, transfer=ready-prep)
        for k in (kinds if i % 2 == 0 else kinds[::-1]):
            net = nets[k]
            begin = perf_counter()
            opt[k].param_groups[0]['lr'] = lr
            opt[k].zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x).flatten(0,1), y.flatten())
            loss.backward()
            torch.cuda.synchronize()
            bw = perf_counter()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            torch.cuda.synchronize()
            clip = perf_counter()
            opt[k].step()
            assert loss.item() == ref[i][k]
            torch.cuda.synchronize()
            end = perf_counter()
            rec[k+'_forward_backward'] = bw-begin
            rec[k+'_clip'] = clip-bw
            rec[k+'_update'] = end-clip
        if i >= 16:
            records.append({k: v*1000 for k, v in rec.items()})
    ms = {k: mean(r[k] for r in records) for k in records[0]}
    with (root/'profile.json').open('x') as f:
        json.dump(dict(mean_ms=ms, samples_ms=records), f, indent=2)
    print(ms, sum(ms.values()))


if __name__ == '__main__':
    main()
