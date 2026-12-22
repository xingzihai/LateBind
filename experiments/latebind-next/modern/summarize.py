"""Collect already measured diagnostics. No private or third-party examples are exported."""
from collections import Counter
import json, argparse
from common import ROOT, RUN, REPORT, write, digest
from decode import load, choose, Codec, generate, prompt
from net import CFG
from evaluate import examples, norm, predictions
from scenes import UNKNOWN, CONFLICT

def regression(mode,w,c):
    # Public regression cases in this repo. Ask each question independently.
    rows=json.loads((ROOT/'tests/modern.json').read_text())
    rows.append(dict(id='between-extra',story=rows[0]['story'],qa=[['浙江在哪里？','']]))
    checks=[(r['id'],i,prompt(c,r['story'],q)[0]) for r in rows for i,(q,_) in enumerate(r['qa'])]
    outputs=generate(w,mode,c,[x for _,_,x in checks])
    return {f'{name}/{i}':z for (name,i,_),z in zip(checks,outputs)}

def summarize(mode):
    path,meta=choose(mode)
    result=dict(**meta,weights_sha256=digest(path),vocab_sha256=digest(RUN/'vocab.json'))
    for split in ('tune','public_dev','dialog_dev','scenes-tune','scenes-challenge'):
        src=json.loads((path.parent/(split+'.report.json')).read_text())
        assert all(src[k]==v for k,v in meta.items()) and src['weights_sha256']==result['weights_sha256']
        result.update(src)
        if split=='dialog_dev': continue
        out=predictions(path.parent/(split+'.answers.jsonl'))
        items=list(examples(split))
        assert set(out)=={r['id'] for r in items}
        concrete=[r for r in items if r['refs'][0] not in (UNKNOWN,CONFLICT)]
        hits=sum(bool(norm(out[r['id']])) and norm(out[r['id']]) in set(map(norm,r['refs'])) for r in concrete)
        result[split].update(concrete_n=len(concrete),concrete_hits=hits,
            top_output_count=Counter(out.values()).most_common(1)[0][1],
            replacement_character=sum('\ufffd' in z for z in out.values()))
        if split.startswith('scenes-'):
            other=json.loads((path.parent/(split+'.contrast.json')).read_text())
            assert all(other[k]==v for k,v in meta.items())
            result[split]['choice']=other['scores']
    result['regression']=regression(mode,load(path),Codec.load())
    write(REPORT/(mode+'-eval.json'),result)
    print(mode,meta, 'public QA',result['public_dev']['questions']['all'],
          'challenge',result['scenes-challenge']['questions']['all'],
          'choice',result['scenes-challenge']['choice']['all'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('modes',nargs='*')
    args=p.parse_args()
    for mode in args.modes or CFG['models']: summarize(mode)
