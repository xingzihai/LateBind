"""Diagnostic only, same trained endpoint on CPU with and without the two prompt reads."""
import json
from pathlib import Path
import sys
import torch
from binding32 import codec
from grade33 import suite
from evaluate33 import load, run
from pair import kinds


if __name__=='__main__':
    torch.set_num_threads(3)
    d=Path(sys.argv[1])
    nets={k:load(d/'long',k,'cpu') for k in kinds}
    for label in ('dev32','new33'):
        tests=suite(d,label)
        on=run(nets,codec(d/'data'),tests)
        nets['late'].skip_plan=True
        off=run({'late':nets['late']},codec(d/'data'),tests)
        nets['late'].skip_plan=False
        for a,b in zip(on,off,strict=True):
            assert a['id']==b['id']
            b['transformer']=a['transformer']
        for name,data in [('cpuon',on),('off',off)]:
            with (d/(name+'-'+label+'.jsonl')).open('x') as out:
                for r in data:
                    print(json.dumps(r),file=out)
            print(name,label,len(data),flush=True)

