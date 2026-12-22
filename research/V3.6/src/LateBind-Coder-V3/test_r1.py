"""Small CPU checks. Does not load any learned weights or run generated code."""
import ast
import json
import unittest

from audit import archived
from prepare_r1 import released, verify_rule, structure
from tasks import Rule, development, partition, variants
from pair import schedule
from paired import page, summary
from dataset import Codec
from model import Model


class R1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.iid, cls.combo = partition()
        cls.codec = Codec(json.loads(released()['vocab.json']))

    def test_regression(self):
        rows, pred = archived()
        base = [r['id'] for r in rows if r['group'] in 'ABC']
        self.assertEqual(len(base), 96)
        self.assertEqual(sum(not any(pred[i][k]['ok'] for k in ('late', 'transformer'))
                             for i in base), 89)

    def test_parameters(self):
        for k in ('late', 'transformer'):
            m = Model(k)
            self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad), 7137920)

    def test_lr(self):
        self.assertEqual(schedule(.00065, 0, 5_000_000), 0)
        self.assertEqual(schedule(.00065, 200_000, 5_000_000), .00065)
        self.assertAlmostEqual(schedule(.00065, 5_001_234, 5_000_000), .00065*.12)

    def test_paired_report(self):
        def row(op, late, transformer):
            def result(match):
                return dict(code='<script>example</script>', eos=True, parsed=True, exact_ast=match)
            return dict(id='rule-'+op+'-2', split='composition', sig='', body='', task='a < b',
                        late=result(late), transformer=result(transformer))
        pairs = [(row('gt', False, False), row('gt', True, False)),
                 (row('ge', False, False), row('ge', True, True))]
        stats = summary(pairs)
        self.assertEqual(stats['candidate']['boundary_pairs_exact'], {'late': 1, 'transformer': 0})
        self.assertEqual(stats['candidate']['paired_delta_ci95'], [.5, .5])
        html = ''.join(page({'composition': pairs}, {'composition': stats}))
        self.assertNotIn('<script>', html)
        self.assertIn('&lt;script&gt;', html)

    def test_holdout(self):
        self.assertTrue(set(self.train).isdisjoint(self.iid+self.combo))
        self.assertTrue(set(self.iid).isdisjoint(self.combo))
        held = {structure(next(variants(r))['body']) for r in self.combo}
        self.assertFalse(held & {structure(next(variants(r))['body']) for r in self.train})
        dev = list(development(self.iid, self.combo))
        self.assertEqual((len(dev), len({r['id'] for r in dev})), (160, 96))
        for row in dev:
            self.assertEqual(len(row['tests']), 16)
            ids, begin = self.codec.pair(row)
            self.assertEqual(self.codec.prompt(row), ids[:begin])
            self.assertEqual(self.codec.dec(ids[begin:-1]), row['body'])
            self.assertTrue(len(ids) <= 320 and len(ids)-begin <= 128)

    def test_oracle_and_contrasts(self):
        for r in self.iid+self.combo:
            verify_rule(r)
            for args, expected in r.tests():
                xs, = ast.literal_eval(args)
                selected = [x for x in xs if x >= r.bound + (not r.inclusive)
                            and (r.divisor == 0 or x % r.divisor != 0)]
                vals = [x*r.amount if r.op == 'times' else x+r.amount for x in selected]
                self.assertEqual(ast.literal_eval(expected), vals if r.reduce == 'list' else sum(vals))
        one = Rule('list', 'plus', 3, 17, True, 2)
        self.assertEqual(one.result([16, 17, 18, 19, 17]), [20, 22, 20])
        self.assertEqual(list(variants(one))[0]['body'].split(' for ')[0], '    return [x + 3')


if __name__ == '__main__':
    unittest.main()
