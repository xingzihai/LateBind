"""All data execution goes through the read-only networkless V2 worker."""
from collections import Counter
from pathlib import Path
import json,sys
from grade import sandbox,grade,digest
from prepare32 import rows


if __name__=='__main__':
    d=Path(sys.argv[1])
    src=Path('runs/v34-extra/tiny-candidates.jsonl')
    assert digest(src)=='ef24c10671966011c9161782c364013cad9a04cb727d75d3368c7d4de525caad'
    items=rows(src)
    scores=grade(sandbox(),[(r['sig']+'\n'+r['body'],r['tests']) for r in items])
    good=[r for r,(reason,n) in zip(items,scores,strict=True) if reason=='pass' and n==len(r['tests'])]
    with (d/'external34.jsonl').open('x') as f:
        for r in good:
            print(json.dumps(r),file=f)
    print(Counter(t for t,_ in scores),len(good),sum(len(r['tests']) for r in good),
          len(set(tuple(r['spec']) for r in good)),Counter(r['spec'][0] for r in good))
