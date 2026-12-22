"""Check complete signature coverage, causal masking and cache reordering."""
import json

import sys
import unittest

import torch

from pair import V2
from dataset import Codec
from infer import prefill
from span import SpanModel, argument_weights
from speed import select_active, cache_bytes


class Span(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = 'cuda' if '--cuda' in sys.argv else 'cpu'
        torch.manual_seed(2702)
        torch.set_num_threads(3)
        cls.net = SpanModel().to(cls.device).eval()
        cls.codec = Codec(json.loads((V2.parent/'runs/r1-v1/control/vocab.json').read_text()))

    def test_coverage(self):
        self.assertEqual(sum(p.numel() for p in self.net.parameters() if p.requires_grad), 7137920)
        self.assertEqual(self.codec.enc('def solve('), [279, 275, 45])
        self.assertEqual(self.codec.enc('):'), [46, 63])
        width = torch.arange(1, 129, device=self.device)
        sep = torch.full_like(width, 8)
        t = torch.arange(160, device=self.device)[None, :]
        w = argument_weights(t, sep, sep+width+6)
        self.assertTrue(torch.equal(w.sum(1), 5*((t >= 12) & (t < 12+width[:, None]))))
        self.assertTrue(torch.equal(w.sum(2), width[:, None].expand(-1, 5)))

    @torch.inference_mode()
    def test_alignment(self):
        prompts = [self.codec.prompt({'task': 'Return a list of values.',
                   'sig': f'def solve({arg}):'}) for arg in ('held_values_q', 'other_recordz', 'field_bytes_t')]
        self.assertEqual(len({len(x) for x in prompts}), 1)
        x = torch.tensor(prompts, device=self.device)
        n = x.size(1)
        suffix = torch.randint(5, 2444, (3, 8), device=self.device)
        full = self.net(torch.cat((x, suffix), 1))
        changed = self.net(torch.cat((x, suffix.flip(1)), 1))
        torch.testing.assert_close(full[:, :n], changed[:, :n], atol=1e-5, rtol=0)
        logits, state = prefill(self.net, x)
        self.assertEqual(tuple(state['m'].shape), (3, 5, 9, 64))
        stream = dict(prompt=n)
        for i in range(n):
            last = self.net.stream(x[:, i], stream)
        torch.testing.assert_close(last, logits, atol=2e-4, rtol=0)
        torch.testing.assert_close(full[:, n-1], logits, atol=2e-4, rtol=0)
        keep = [2, 0]
        select_active(state, keep)
        for i in range(suffix.size(1)):
            step = self.net.stream(suffix[keep, i], state)
            torch.testing.assert_close(step, full[keep, n+i], atol=2e-4, rtol=0)
        for i in keep:
            one, _ = prefill(self.net, x[i:i+1])
            torch.testing.assert_close(one[0], logits[i], atol=2e-4, rtol=0)
            self.assertEqual(one.argmax().item(), logits[i].argmax().item())

    @torch.inference_mode()
    def test_long(self):
        x = torch.randint(5, 2444, (1, 2048), device=self.device)
        tail = [2] + self.codec.enc('def solve(first_value, second_value):') + [3]
        x[0, 0] = 1
        x[0, -len(tail)-1:-1] = torch.tensor(tail, device=self.device)
        ref = self.net(x)
        scores, state = prefill(self.net, x[:, :-1])
        torch.testing.assert_close(ref[:, -2], scores, atol=2e-4, rtol=0)
        torch.testing.assert_close(ref[:, -1], self.net.stream(x[:, -1], state), atol=2e-4, rtol=0)
        self.assertEqual(cache_bytes(state), 335*1024)


if __name__ == '__main__':
    unittest.main(argv=[s for s in sys.argv if s != '--cuda'])
