"""Two post hoc interventions on a frozen network. Neither reads answers, neither is used for selection."""
import json,sys
from pathlib import Path
import torch
from binding32 import codec
from evaluate34 import run,load
from grade34 import suite


if __name__=='__main__':
    d=Path(sys.argv[1])
    torch.set_num_threads(3)
    nets={k:load(d/'long',k,'cpu') for k in ('late','transformer')}
    c=codec(d/'data')
    for label in ('dev32','new33','extra33','novel34'):
        prompts=[dict(id=r['id'],task=r['task'],sig=r['sig'],split=r.get('change',r['split']))
                 for r in suite(d,label)]
        for mode in ('cpuon','off','rotate'):
            nets['late'].skip_plan=(mode=='off')
            nets['late'].intervention='rotate' if mode=='rotate' else None
            records=run(nets if mode=='cpuon' else {'late':nets['late']},c,prompts)
            if mode=='cpuon':
                original=records
            else:
                for r,s in zip(records,original,strict=True):
                    assert r['id']==s['id']
                    r['transformer']=s['transformer']
            with (d/(mode+'-'+label+'.jsonl')).open('x') as f:
                for r in records:
                    print(json.dumps(r),file=f)
            print(mode,label,len(records),flush=True)

