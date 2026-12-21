"""After the endpoint, check all raw training sources for overlap with each suite."""
from collections import defaultdict
from itertools import chain
from pathlib import Path
import json
import re
import sys

from audit32 import signature,features
from prepare_r1 import normalize
from parent34 import OLD
from prepare34 import additions
from audit33 import training as old_training
from grade34 import HERE,P,suite,rows,digest


def training(d):
    yield from old_training(OLD)
    yield from additions(d)


def trigrams(text):
    words=re.findall(r'[a-z]+|[0-9]+',text.lower())
    return set(zip(words,words[1:],words[2:]))


def main(d):
    assert json.loads((d/'long/summary.json').read_text())['seen'] >= P['long']['tokens_each']
    held={k:suite(d,k) for k in ['h3','h2','h1','legacy32','reg32','dev32','new33','traffic32','extra33','novel34']}
    wanted=defaultdict(set)
    def keys(r):
        return {**features(r),'verbatim':signature(r['task'])}
    for r in chain.from_iterable(held.values()):
        for k,v in keys(r).items():
            wanted[k].add(v)
    index=defaultdict(set)
    cache={}
    total=0
    blind={r['id']:trigrams(r['task']) for r in held['h3']}
    inverted=defaultdict(set)
    for key,tri in blind.items():
        for gram in tri:
            inverted[gram].add(key)
    best={key:0. for key in blind}
    for r in training(d):
        total+=1
        tri=trigrams(r['task'])
        for key in set().union(*(inverted[g] for g in tri if g in inverted)):
            best[key]=max(best[key],len(tri & blind[key])/len(tri | blind[key]))
        if r['body'] not in cache:
            cache[r['body']]=features(r)
        values=dict(cache[r['body']],task=signature(normalize(r['task'])),verbatim=signature(r['task']))
        for k,v in values.items():
            if v in wanted[k]:
                index[k,v].add(r['group'])
    assert total==sum(r['rows'] for r in json.loads((d/'data/manifest.json').read_text())['stats'].values())
    report={'train_records':total,'h3_max_word_trigram_jaccard':best}
    print('H3 maximum prompt trigram Jaccard',max(best.values()))
    for label,items in held.items():
        details=[]
        for r in items:
            matches={k:sorted(index[k,v]) for k,v in keys(r).items() if (k,v) in index}
            if matches:
                details.append(dict(id=r['id'],split=r.get('change',r.get('split')),matches=matches))
        counts={k:sum(k in row['matches'] for row in details) for k in wanted}
        print(label,counts)
        report[label]=dict(n=len(items),hits=counts,details=details)
    (d/'overlap.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
