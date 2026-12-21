"""Compare a single prompt with the frozen pair. Print decoded text, never execute it."""
import argparse
import json
from pathlib import Path
import torch

from binding32 import codec
from evaluate34 import load,run
from pair import kinds,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task')
    p.add_argument('--sig',default='def solve(nums):')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--root',type=Path,default=Path('runs/v34-100m'))
    p.add_argument('--symbolic',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    d=a.root
    conf=json.loads((d/'long/settings.json').read_text())
    manifest=d/'data/manifest.json'
    if conf['pack']!=sha(manifest) or sha(d/'data/vocab.json')!=json.loads(manifest.read_text())['hashes']['vocab.json']:
        p.error('Wrong data or vocabulary for these weights')
    c=codec(d/'data')
    r=dict(task=a.task,sig=a.sig,id='demo',split='demo')
    if len(c.prompt(r))+128>2048:
        p.error('Prompt and signature must fit in 1920 tokens')
    nets={k:load(d/'long',k,a.device) for k in kinds}
    prediction,=run(nets,c,[r])
    for k in kinds:
        v=prediction[k]
        print(k, len(v['tokens']), 'EOS' if v['eos'] else 'length limit')
        if 'plan' in v:
            from labels34 import explain,labels
            print('Predicted structural fields',explain(v['plan']))
            try:
                print('Fields in decoded code',explain(labels(v['code'])))
            except (SyntaxError,IndexError,ValueError,AttributeError,TypeError,RecursionError):
                print('Cannot extract structural fields')
        print(v['code'])
        if a.symbolic:
            print(v['symbolic'])


if __name__=='__main__':
    main()
