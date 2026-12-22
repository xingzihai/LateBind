"""Post-freeze, post-training overlap check. No training data is changed by this check."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import hashlib

from grade32 import unpack, P32
from prepare32 import rows
from prepare_r1 import structure,normalize
from dataset import canonical


def signature(text):
    return hashlib.sha256(text.encode()).digest()


def features(r):
    return {'task':signature(normalize(r['task'])),'canonical':signature(canonical(r['body'])),
            'skeleton':signature(structure(r['body']))}


def main(d):
    summary=json.loads((d/'long/summary.json').read_text())
    if summary['seen'] < P32['long']['tokens_each']:
        raise ValueError('Training not finished')
    tests=[(label,unpack(d,label)) for label in ['h1','legacy32','reg32','dev32','traffic32']]
    all_features={label:[features(r) for r in tasks] for label,tasks in tests}
    wanted=defaultdict(set)
    for suite in all_features.values():
        for feat in suite:
            for kind,v in feat.items():
                wanted[kind].add(v)
    bank=defaultdict(set)
    cache={}
    for src in [Path('runs/r1-v1/candidate/train.jsonl'),d/'data/exercises.jsonl',d/'data/verified.jsonl']:
        for r in rows(src):
            if r['body'] not in cache:
                cache[r['body']]=features(r)
            fp=dict(cache[r['body']],task=signature(normalize(r['task'])))
            for kind,v in fp.items():
                if v in wanted[kind]:
                    bank[kind,v].add(r['group'])
    report={}
    for label,items in tests:
        matches=[]
        for r,feat in zip(items,all_features[label],strict=True):
            evidence={kind:sorted(bank[kind,v]) for kind,v in feat.items() if (kind,v) in bank}
            if evidence:
                matches.append(dict(id=r['id'],split=r.get('change',r.get('split')),matches=evidence))
        report[label]=dict(n=len(items),hits={k:sum(k in r['matches'] for r in matches) for k in wanted},
                           details=matches)
        print(label,report[label]['hits'])
    (d/'overlap.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
