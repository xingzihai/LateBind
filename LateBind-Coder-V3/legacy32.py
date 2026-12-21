"""Secondary, unselected regressions on V2's controlled and MBPP splits."""
from pathlib import Path
import json
import sys
from binding32 import codec,names
from suite32 import save
from prepare32 import sha, rows
from evaluate import rewrite

if __name__=='__main__':
    root=Path(sys.argv[1])
    release=Path('runs/r1-v1/candidate/test.jsonl')
    assert sha(release)=='e0659c2d55710baa788b7f9d6bff838a333f9722bb369f80a43e83af3c32604f'
    original=rows(release)
    c=codec(root/'data')
    tests=[dict(r,split='mbpp' if r['group']=='mbpp-test' else 'controlled') for r in original]
    tests.extend(dict(r,split='reworded',task=rewrite(r['task'])) for r in original if r['group']!='mbpp-test')
    assert len(tests)==534
    for r in tests:
        seq,p=c.pair(r)
        assert c.decode(seq[p:-1],r['sig'])==r['body']
    save(root/'legacy32.jsonl',tests)
