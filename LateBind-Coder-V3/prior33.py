"""Cross-version diagnostic. V3.2 final pair, CPU, on V3.3's new wording probes."""
import json
from pathlib import Path
import sys
import torch

from binding32 import codec
from grade33 import suite
from evaluate32 import load, run
from pair import kinds


if __name__=='__main__':
    torch.set_num_threads(3)
    d=Path(sys.argv[1])
    original=Path('runs/v32-100m/long')
    nets={k:load(original,k,'cpu') for k in kinds}
    items=run(nets,codec(d/'data'),suite(d,'new33'))
    with (d/'prior-new33.jsonl').open('x') as out:
        for r in items:
            print(json.dumps(r),file=out)
