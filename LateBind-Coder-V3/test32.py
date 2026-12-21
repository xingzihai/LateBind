"""Unit checks for pointer resolution, protocol and candidate generation."""
import json
from pathlib import Path
import unittest

from binding32 import codec,names
from grade32 import unpack
from prepare32 import rows,sha


class Pointer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path('runs/v32-100m')
        cls.c=codec(cls.root/'data')

    def test_roundtrip(self):
        sig='def solve(long_var_x, a, b, f12, stuff):'
        words=names(sig)
        src='    return (f12, a, long_var_x,stuff, b, a_1, "测试")'
        ids=self.c.encode(src,words)
        self.assertEqual(self.c.decode(ids,sig),src)
        self.assertIn('a_1',self.c.decode(ids,sig,symbolic=True))
        self.assertEqual(self.c.decode([250,251,258,259],sig),'long_var_x long_var_xstuff stuff')
        self.assertEqual(self.c.decode([254],'def solve(one):'),'<arg2>')
        self.assertFalse(any(250<=v<260 for v in self.c.enc('中文🙂xyz\U0010ffff')))

    def test_scope(self):
        a,b='def solve(first, second):','def solve(second, first):'
        seq=self.c.encode('    return first - second',names(a))
        self.assertEqual(self.c.decode(seq,b),'    return second - first')
        self.assertRaises(ValueError,names,'def solve(v, v):')
        self.assertRaises(ValueError,names,'def solve(a,b,c,d,e,f):')

    def test_suites(self):
        ids=set(json.loads((self.root/'data/train-names.json').read_text()))
        for label in ['dev32','reg32','traffic32']:
            for task in unpack(self.root,label):
                seq,start=self.c.pair(task)
                self.assertEqual(self.c.prompt(task),seq[:start])
                self.assertEqual(self.c.decode(seq[start:-1],task['sig']),task['body'])
                if task['split'] in ('fresh','two','swap','traffic'):
                    self.assertFalse(set(names(task['sig']))&ids)

    def test_pack(self):
        folder=self.root/'data'
        manifest=json.loads((folder/'manifest.json').read_text())
        for k,v in manifest['hashes'].items():
            self.assertEqual(sha(folder/k),v)
        self.assertEqual(len(rows(folder/'verified.jsonl')),14812)


if __name__=='__main__':
    unittest.main()
