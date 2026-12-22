from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import RUN, ROOT, read, digest
from tokenizer import Codec, START, V
from evaluate import examples, score
from corpus import canon

for kind in ('corpus','scenes','tokenizer'):
    report=json.loads((RUN/(kind+'.json')).read_text())
    assert report==json.loads((ROOT/'modern/reports'/(kind+'.json')).read_text())
    if kind=='tokenizer':
        assert digest(RUN/'vocab.json')==report['sha256']
    else:
        for s,meta in report.get('splits',report).items():
            path=RUN/((('scenes-' if kind=='scenes' else '')+s)+'.jsonl')
            assert digest(path)==meta['sha256']
c=Codec.load()
for s in ('今天☔️。🙂','[BOS] 测试 㐀\t🙂','a\x00b','<answer>','𠮷野家',''):
    assert c.decode(c.encode(s))==s and all(8<=i<V for i in c.encode(s))
seen=set()
for name in ('train','tune','public_dev','dialog_dev','scenes-train','scenes-tune','scenes-challenge'):
    texts={canon(r['text']) for r in read(RUN/(name+'.jsonl'))}
    assert not seen.intersection(texts)
    seen.update(texts)
for s in ('tune','scenes-tune','public_dev','scenes-challenge'):
    items=list(examples(s))
    gold={r['id']:r['refs'][0] for r in items}
    assert score(items,gold)['questions']['all']['em']==1
    assert score(items,dict.fromkeys(gold,''))['questions']['all']['em']==0
    gold.popitem()
    try: score(items,gold)
    except ValueError: pass
    else: raise AssertionError('missing predictions accepted')
print('data and scorer checks passed')
