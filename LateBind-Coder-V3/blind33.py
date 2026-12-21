"""Export prompt-only copies after the frozen endpoint. Keep tests on the scoring host."""
import json
import sys
from pathlib import Path
from grade33 import P, suite, digest, HERE


def export(d, frozen):
    summary = json.loads((d/'long/summary.json').read_text())
    settings = json.loads((d/'long/settings.json').read_text())
    assert settings['seed'] == P['long']['seed'] and settings['pack'] == P['train_manifest']
    assert summary['seen'] >= P['long']['tokens_each'] and all(
        k + '.pt' in summary['sha256'] for k in ('late', 'transformer'))
    assert digest(frozen) == (HERE/'h2.sha256').read_text().split()[0]
    with (d/'h2.jsonl').open('xb') as f:
        f.write(frozen.read_bytes())
    for label in ('h1','h2'):
        tasks = suite(d,label)
        dest = d/(label+'-prompts.jsonl')
        with dest.open('x') as out:
            for r in tasks:
                print(json.dumps({k:r[k] for k in ('id','split','task','sig')}), file=out)
        print(label, len(tasks), digest(dest))


if __name__ == '__main__':
    export(*map(Path, sys.argv[1:]))

