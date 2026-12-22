"""After training only. Export just H1 prompts to the inference host."""
from pathlib import Path
import sys
import json
from grade32 import P32, digest, unpack

if __name__=='__main__':
    d=Path(sys.argv[1])
    run=json.loads((d/'long/summary.json').read_text())
    cfg=json.loads((d/'long/settings.json').read_text())
    assert run['seen']>=P32['long']['tokens_each'] and cfg['seed']==P32['long']['seed']
    assert cfg['pack']==P32['train_manifest']
    source=Path('runs/r1-blind/holdout-v1.jsonl')
    assert digest(source)==P32['suite']['h1']
    with (d/'h1.jsonl').open('xb') as f:
        f.write(source.read_bytes())
    with (d/'h1-prompts.jsonl').open('x') as f:
        for r in unpack(d,'h1'):
            print(json.dumps({k:r[k] for k in ('id','task','sig','split')}),file=f)
