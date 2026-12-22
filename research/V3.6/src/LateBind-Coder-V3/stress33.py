"""Exploratory CPU stress test designed during training, separate from all frozen metrics."""
from pathlib import Path
import sys
import json
from tasks import partition,variants
from grade33 import score, references, sandbox, digest, rows
from binding32 import codec

HERE=Path(__file__).resolve().parent
KEYS=['extra-condition','extra-result','extra-synonym','extra-exclude']


def make():
    for t in partition()[1]:
        example=next(variants(t))
        name=example['name']
        cond=('at least ' if t.inclusive else 'greater than ')+str(t.bound)
        cond+=f' and not divisible by {t.divisor}' if t.divisor else ''
        op=f'add {t.amount} to each' if t.op=='plus' else f'multiply each by {t.amount}'
        keep=f'Select numbers in {name} that are {cond}.'
        action=f'Then {op}.'
        form='Return a list of the results.' if t.reduce=='list' else 'Return the sum of the results.'
        action2=f'increase each by {t.amount}' if t.op=='plus' else f'scale each by {t.amount}'
        limit='no smaller than' if t.inclusive else 'strictly larger than'
        filt=f', excluding multiples of {t.divisor},' if t.divisor else ''
        output='Give back the resulting list in the original order.' if t.reduce=='list' else 'Give back the total of the results.'
        opposite='less than' if t.inclusive else 'less than or equal to'
        reject=f' or divisible by {t.divisor}' if t.divisor else ''
        texts=[f'{keep} {action} {form}',f'{form} {keep} {action}',
               f'For the entries in {name} {limit} {t.bound}{filt} {action2}. {output}',
               f'Discard any element of {name} that is {opposite} {t.bound}{reject}. For the rest, {op}. {form}']
        for key,text in zip(KEYS,texts,strict=True):
            yield dict(example,task=text,split=key,tests=t.tests())


def save(file,items):
    with file.open('x') as f:
        for r in items:
            print(json.dumps(r),file=f)


def main(mode,d):
    stimuli=d/'extra33.jsonl'
    if mode=='make':
        save(stimuli,make())
        print(digest(stimuli))
        return
    assert digest(stimuli)==(HERE/'stress33.sha256').read_text().split()[0]
    tests=rows(stimuli)
    assert tests==list(make())
    c=codec(d/'data')
    if mode=='grade':
        cmd=sandbox()
        references(cmd,tests)
        for tag in sys.argv[3:]:
            score(cmd,d,'extra33',tag,tests,c,d/'scores')
        return
    import torch
    import evaluate32,evaluate33
    torch.set_num_threads(3)
    assert mode in ('prior','long')
    version,path=(evaluate32,Path('runs/v32-100m/long')) if mode=='prior' else (evaluate33,d/'long')
    nets={k:version.load(path,k,'cpu') for k in ('late','transformer')}
    save(d/(mode+'-extra33.jsonl'),version.run(nets,c,tests))


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
