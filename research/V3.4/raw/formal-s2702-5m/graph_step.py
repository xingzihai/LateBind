"""FP32 CUDA graph replay for paired training, with ordinary AdamW checkpoints."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


def backward(net, x, y):
    loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
    loss.backward()
    # Checking on the host during capture would synchronize the stream.
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=False)
    return torch.stack((loss.detach(), norm.detach()))


@dataclass
class Recording:
    graph: torch.cuda.CUDAGraph
    stats: torch.Tensor
    grads: tuple


class GraphPair:
    """One recording per model and length bucket. No extra updates on first use."""
    def __init__(self, nets, optim, max_buckets=24):
        self.nets, self.optim = nets, optim
        self.params = {k: tuple(net.parameters()) for k, net in nets.items()}
        self.buffers, self.recordings = {}, {}
        self.stream = torch.cuda.Stream()
        self.max_buckets = max_buckets
        self.calls = self.fallback = 0

    def capture(self, key, k, x, y):
        net = self.nets[k]
        graph = torch.cuda.CUDAGraph()
        net.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph, stream=self.stream):
            stats = backward(net, x, y)
        self.recordings[key, k] = Recording(graph, stats, tuple(p.grad for p in self.params[k]))

    def step(self, x, y, order, lr):
        key = tuple(x.shape)
        if (x.shape != y.shape or x.dtype != torch.long or y.dtype != torch.long or
                not x.is_cuda or x.device != y.device):
            raise ValueError('Expected matching CUDA long batches')
        # Initialize the CUDA libraries on a side stream before any capture.
        warm = self.calls < 4
        if not warm and key not in self.buffers:
            free, _ = torch.cuda.mem_get_info()
            if len(self.buffers) < self.max_buckets and free > 2*2**30:
                self.buffers[key] = (torch.empty_like(x), torch.empty_like(y))
        stats = []
        if not warm and key in self.buffers:
            bx, by = self.buffers[key]
            bx.copy_(x)
            by.copy_(y)
            for k in order:
                if (key, k) not in self.recordings:
                    self.capture(key, k, bx, by)
                record = self.recordings[key, k]
                # Backward writes to the addresses it saw during capture.
                for p, g in zip(self.params[k], record.grads, strict=True):
                    p.grad = g
                record.graph.replay()
                stats.append(record.stats)
        else:
            self.fallback += int(not warm)
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for k in order:
                    self.nets[k].zero_grad(set_to_none=True)
                    stats.append(backward(self.nets[k], x, y))
            torch.cuda.current_stream().wait_stream(self.stream)
        values = torch.stack(stats).tolist()
        if any(not math.isfinite(v) for pair in values for v in pair):
            raise FloatingPointError('Nonfinite loss or gradient, skipped both updates')
        for k in order:
            self.optim[k].param_groups[0]['lr'] = lr
            self.optim[k].step()
        self.calls += 1
        return {k: pair[0] for k, pair in zip(order, values, strict=True)}
