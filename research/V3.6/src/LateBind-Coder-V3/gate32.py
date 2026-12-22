"""Check paired seed logs and verified completions before permitting the full run."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from grade32 import digest, P32, KINDS, rows


def gate(root):
    p=P32['validation']
    passed={k:0 for k in KINDS}
    if (root/'seeds.status').read_text().strip()!='0':
        raise ValueError('Seed runs not finished')
    assert digest(root/'data/manifest.json')==P32['train_manifest']
    seen=[]
    for s in p['seeds']:
        folder=root/f'seed-{s}'
        summary=json.loads((folder/'summary.json').read_text())
        cfg=json.loads((folder/'settings.json').read_text())
        assert (cfg['seed'],cfg['params'],cfg['tokens'],cfg['pack'],cfg['precision'],cfg['batch_tokens'])==(
            s,7137920,p['tokens_each'],P32['train_manifest'],P32['train']['precision'],P32['train']['batch_tokens'])
        path,=folder.glob('steps*.jsonl')
        steps=rows(path)
        assert len(steps)==summary['steps']
        assert steps[-2]['seen']<p['tokens_each']<=steps[-1]['seen']==summary['seen']
        assert all(len(r['batch_id'])==64 and all(math.isfinite(r[k]) for k in KINDS) for r in steps)
        seen.append(steps[0]['batch_id'])
        tag=f'seed-{s}-dev32'
        results=json.loads((root/'scores'/(tag+'.json')).read_text())
        assert results['sha256']==digest(root/(tag+'.jsonl')) and results['suite']==P32['suite']['dev32']
        assert len(rows(root/'scores'/(tag+'.jsonl')))==256
        for k in KINDS:
            passed[k]+=results['results']['fresh'][k]['ok']>=16
    assert len(set(seen))==len(seen) and min(passed.values())>=2
    print('Eligible for long run',passed)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    gate(parser.parse_args().root)
