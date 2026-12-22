"""Attach static labels to the V3.3 training pool, retaining exact token streams and multiplicities."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,sys
from audit33 import training
from binding32 import codec
from labels34 import labels
from prepare32 import sha

OLD=Path('runs/v33-100m')


def key(p,ids):
    return hashlib.sha256(json.dumps([p,ids],separators=(',',':')).encode()).digest()


def rebuild(d):
    assert sha(OLD/'data/manifest.json')=='e3783674e5bf7a686d7b477805e40a4c573d751e40068203d54d0de2287ac3ba'
    hashes=json.loads((OLD/'data/manifest.json').read_text())['hashes']
    assert sha(d/'data/vocab.json')==hashes['vocab.json']
    c=codec(d/'data')
    tags=defaultdict(list)
    for r in training(OLD):
        seq,p=c.pair(r)
        tags[key(p,seq)].append(labels(r['sig']+'\n'+r['body']))
    stats=Counter()
    with (d/'data/parent.jsonl').open('x') as f:
        for name in ['batches.jsonl','external.jsonl','additions.jsonl']:
            src=OLD/'data'/name
            assert sha(src)==hashes[name]
            for row in src.open():
                group,p,seq=json.loads(row)
                options=tags[key(p,seq)]
                assert len(set(options))==1
                plan=options.pop()
                print(json.dumps([group,p,seq,plan],separators=(',',':')),file=f)
                stats[group]+=1
        assert not any(tags.values()) and sum(stats.values())==144007
    print(stats,sha(d/'data/parent.jsonl'))


if __name__=='__main__':
    rebuild(Path(sys.argv[1]))
