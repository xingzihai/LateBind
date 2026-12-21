"""Interleave three decoders on identical requests and retain all timed completions."""
import argparse
import asyncio
import itertools
import json
from pathlib import Path
import random

import torch
from pair import V2, sha, verify
from span import make_model
from dataset import Codec, save
from speed import fixed, wave, summarize


def network(folder, kind, device):
    meta = json.loads((folder/'settings.json').read_text())
    summary = json.loads((folder/'summary.json').read_text())
    path = folder/(kind+'.pt')
    if sha(path) != summary['sha256'][path.name]:
        raise ValueError('Weights mismatch')
    net = make_model(kind, meta.get('binding', 'tail'))
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return net.to(device).eval()


async def benchmark(nets, c, pool, probes, out):
    # Two appearances at each position over all six permutations.
    orders = list(itertools.permutations(nets))
    random.Random(2702).shuffle(orders)
    results, scored = [], []
    for n in [1, 8, 32, 128]:
        warm = pool[:n]
        x = torch.tensor([c.prompt(r) for r in warm], device='cuda')
        for m in nets.values():
            fixed(m, x, 48)
            await wave(m, warm, c, 72)
        for rep, order in enumerate(orders):
            samples = pool[(rep+1)*n:(rep+2)*n]
            assert len(samples) == n
            x = torch.tensor([c.prompt(r) for r in samples], device='cuda')
            for name in order:
                m = nets[name]
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                f = fixed(m, x, 48)
                w = await wave(m, samples, c, 72)
                peak = (torch.cuda.max_memory_allocated() - base) / 2**20
                results.append(dict(n=n, name=name, rep=rep, fixed=f, wave=w, extra_MiB=peak,
                                    prompt_ids=[r['id'] for r in samples]))
        save(out/'times.json', results)
        save(out/'speed.json', summarize(results))
        print(n, {k: round(v['tps'], 1) for k, v in summarize(results)[str(n)].items()}, flush=True)
    # Each wave has 128 distinct supplemental prompts, 33 tokens each.
    for rep, order in enumerate(orders):
        for name in order:
            w = await wave(nets[name], probes, c, 128)
            scored.append(dict(name=name, rep=rep, **w))
    save(out/'traffic.json', scored)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, default=V2.parent/'runs/r1-v1')
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    verify(a.data/'candidate')
    c = Codec(json.loads((a.data/'control/vocab.json').read_text()))
    rows = map(json.loads, (a.data/'control/train.jsonl').read_text().splitlines())
    pool = [r for r in rows if r['group'] in ('list', 'sum', 'loop') and len(c.prompt(r)) == 26]
    random.Random(182).shuffle(pool)
    probe_file = a.root/'probes.jsonl'
    probes = [r for r in map(json.loads, probe_file.read_text().splitlines()) if r['split'] == 'wave']
    assert len(probes) == 128 and all(len(c.prompt(r)) == 33 for r in probes)
    a.out.mkdir(parents=True, exist_ok=False)
    nets = {label: network(a.root/folder, kind, 'cuda') for label, folder, kind in
            [('late30','candidate','late'), ('span31','span','late'), ('transformer','candidate','transformer')]}
    save(a.out/'metadata.json', dict(torch=str(torch.__version__), hardware=torch.cuda.get_device_name(),
                                    probes=sha(probe_file), prompt_ids=[r['id'] for r in probes]))
    asyncio.run(benchmark(nets, c, pool, probes, a.out))


if __name__ == '__main__':
    main()
