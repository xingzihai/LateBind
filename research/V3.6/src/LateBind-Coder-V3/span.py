"""V3.1. Allocate the last five late-read slots across the entire argument span."""
import torch
import torch.nn.functional as F

from model import D, Model, heads


def argument_weights(t, sep, go):
    """Uniformly resample [sep+4, go-2) to 5 bins by exact overlap in fifths.

    Every verified V2 signature is tokenized as def, ' solve', '(', args, ')', ':'.
    Delimiters remain causal inputs to the backbone but are not copied into argument bins.
    For zero arguments, fall back to the original five positions.
    """
    start = sep + 4
    width = (go - 2 - start).clamp_min(0)
    i = torch.arange(5, device=sep.device)[None, :, None]
    x = 5 * (t[:, None, :] - start[:, None, None])
    w = width[:, None, None]
    overlap = (torch.minimum(x + 5, (i+1)*w) - torch.maximum(x, i*w)).clamp_min(0)
    fallback = t[:, None, :] == (go[:, None, None] - 1 - i).clamp_min(0)
    return torch.where(w > 0, overlap, fallback)


class SpanModel(Model):
    def __init__(self):
        super().__init__('late')
        # Order is otherwise lost in a permutation-invariant attention read.
        phase = torch.arange(5)[:, None] * (2*torch.pi/5)
        phase = phase * (1 + torch.arange(D//2) % 4)[None, :]
        position = torch.stack((phase.sin(), phase.cos()), -1).flatten(1)
        self.register_buffer('slot_position', position * .25, persistent=False)

    def slots(self, h, sep, go):
        t = torch.arange(h.shape[1], device=h.device)[None, :]
        half = sep[:, None]//2
        prompt = torch.stack(((t > 0) & (t <= half), (t > half) & (t < sep[:, None]),
                              t == sep[:, None], t == go[:, None]), 1)
        args = argument_weights(t, sep, go)
        mix = torch.cat((prompt, args), dim=1).to(h.dtype)
        memory = F.layer_norm(F.normalize(mix, p=1, dim=-1) @ h, (D,))
        ordered = torch.cat((memory[:, :4], memory[:, 4:] + self.slot_position), dim=1)
        return heads(self.memory(ordered))


def make_model(kind, binding):
    if binding not in ('tail', 'span'):
        raise ValueError(binding)
    return SpanModel() if binding == 'span' and kind == 'late' else Model(kind)
