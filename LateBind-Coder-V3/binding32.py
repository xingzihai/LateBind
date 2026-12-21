"""A shared, invertible five-slot argument vocabulary. Never sees target code at inference."""
import json
from pathlib import Path
import re
import sys

from audit import V2
sys.path.insert(0, str(V2))
from dataset import Codec, pieces


def names(sig):
    match = re.fullmatch(r'def solve\(([A-Za-z_0-9, ]*)\):', sig)
    if not match:
        raise ValueError(sig)
    args = tuple(x.strip() for x in match[1].split(',') if x.strip())
    if len(set(args)) != len(args) or len(args) > 5 or not all(x.isidentifier() for x in args):
        raise ValueError(sig)
    return args


class BindCodec(Codec):
    """IDs 250..259 would require illegal UTF-8 bytes F5..FE in the old byte fallback."""
    def encode(self, text, args):
        out = []
        for word in pieces(text):
            bare = word.removeprefix(' ')
            if bare in args:
                out.append(250 + 2*args.index(bare) + (bare != word))
            elif word in self.d:
                out.append(self.d[word])
            else:
                out.extend(v+5 for v in word.encode())
        return out

    def prompt(self, r):
        args = names(r['sig'])
        return [1]+self.encode(r['task'], args)+[2]+self.encode(r['sig'], args)+[3]

    def pair(self, r):
        ids = self.prompt(r)
        return ids+self.encode(r['body'], names(r['sig']))+[4], len(ids)

    def decode(self, ids, sig, *, symbolic=False):
        args = names(sig)
        result = []
        for t in ids:
            if 250 <= t < 260:
                i, space = divmod(t-250, 2)
                marker = f'<arg{i}>'
                name = marker if symbolic or i >= len(args) else args[i]
                result.append((' '*space+name).encode())
            elif t >= 261:
                result.append(self.v[t-261].encode())
            else:
                result.append(bytes([t-5]) if t >= 5 else b'<?>')
        return b''.join(result).decode(errors='replace')

    def dec(self, ids):
        raise ValueError('Use decode(ids, sig) with the corresponding request signature')


def codec(root):
    return BindCodec(json.loads((Path(root)/'vocab.json').read_text()))

