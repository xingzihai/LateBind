"""Inspect behavior on synthetic confirmation only. Include failures beside successes."""
from collections import Counter
import json
from shortcuts import OUT,REPORT,write,read
from mix_eval import category
from common import digest

def run():
    path=OUT/'confirm.jsonl'
    rows=list(read(path))
    assert all(r['kind']!='cmrc' and r['group'].startswith('confirm-') for r in rows)
    results={}
    for head in ['extract','generate','token','span']:
        for seed in (11,23,47):
            name=f'mix-read-{head}-{seed}-confirm'
            pred=list(read(OUT/(name+'.answers')))
            stats=json.loads((REPORT/(name+'.json')).read_text())
            assert stats['data_sha256']==digest(path)
            keep=[i for i,(r,z) in enumerate(zip(rows,pred,strict=True)) if category(r)=='composed' and r['a']==z]
            assert len(keep)==stats['by_type']['composed']['hits']
            ids=sorted({i//2 for i in keep})
            # The first successful pair by dataset order plus a fixed failure control.
            controls=[next(i//2 for i,r in enumerate(rows) if r['kind']==k) for k in ('list','split','direction')]
            examples=[]
            for j in sorted(set(ids[:1]+controls)):
                for i in [2*j,2*j+1]:
                    r=rows[i]
                    examples.append(dict(row=i,group=r['group'],kind=r['kind'],text=r['text'],q=r['q'],
                        ref=r['a'],out=pred[i],correct=pred[i]==r['a']))
            results[name]=dict(distinct=len(set(pred)),top=Counter(pred).most_common(4),
                 composed_correct_by_kind=Counter(rows[i]['kind'] for i in keep),examples=examples)
    write(REPORT/'examples.json',results)

if __name__=='__main__': run()
