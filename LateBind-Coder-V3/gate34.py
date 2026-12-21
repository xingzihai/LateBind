"""Require verified, complete paired validation; no seed is selected by its score."""
from pathlib import Path
import sys,json,math
from grade34 import P,rows,digest,suite

if __name__=='__main__':
    d=Path(sys.argv[1])
    assert (d/'seeds.status').read_text().strip()=='0'
    assert digest(d/'data/manifest.json')==P['train_manifest']
    fingerprints=set()
    for s in P['validation']['seeds']:
        folder=d/f'seed-{s}'
        meta=json.loads((folder/'settings.json').read_text())
        summary=json.loads((folder/'summary.json').read_text())
        assert (meta['seed'],meta['tokens'],meta['params'],meta['pilot'],meta['planner'],meta['pack'])==(
            s,5_000_000,7137920,True,True,P['train_manifest'])
        log,=folder.glob('steps-*.jsonl')
        steps=rows(log)
        fingerprints.add(steps[0]['batch_id'])
        assert len(steps)==summary['steps']
        assert steps[-2]['seen']<meta['tokens']<=steps[-1]['seen']==summary['seen']
        for k in ('late','base','transformer','noloss'):
            assert all(math.isfinite(r[k]) for r in steps)
        for key in ['dev32','new33','extra33','novel34']:
            stem=f'seed-{s}-{key}'
            report=json.loads((d/'scores'/(stem+'.json')).read_text())
            assert report['sha256']==digest(d/(stem+'.jsonl')) and report['suite']==P['suite'][key]
            assert len(rows(d/'scores'/(stem+'.jsonl')))==len(suite(d,key))
        print(s,len(steps),steps[-1]['seen'],'verified')
    assert len(fingerprints)==3
    print('All three matched seeds finished. Long-run seed:',P['long']['seed'])
