"""Verify raw token streams and score in a separate minimal networkless worker."""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path

from audit import KINDS
from binding32 import codec
from grade import digest,grade,sandbox,PROTOCOL
from grade32 import check_output,describe,references,rows,traffic

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'protocol34.json').read_text())


def suite(root,label):
    path=root/(label+'.jsonl')
    expected=(HERE/'h3.sha256').read_text().split()[0] if label=='h3' else P['suite'][label]
    if digest(path)!=expected:
        raise ValueError('Changed suite: '+label)
    result=rows(path)
    if label in ('h1','h2','h3'):
        return [dict(r,split=label+'-'+r['group']) for r in result]
    return result


def stats(items,models):
    groups=defaultdict(list)
    for r in items:
        groups[r['split']].append(r)
    result={}
    for key,part in groups.items():
        d=result[key]={'n':len(part)}
        for k in models:
            vals=[r[k] for r in part]
            d[k]={metric:sum(r[metric] for r in vals) for metric in
                 ('ok','passed','cases','parsed','reads_all','eos')}
            d[k]['reasons']=Counter(r['reason'] for r in vals)
        for k in models[1:]:
            d['both_'+k]=sum(r['late']['ok'] and r[k]['ok'] for r in part)
    return result


def score(cmd,root,label,run,tests,c,out):
    source=root/(run+'-'+label+'.jsonl')
    items=rows(source)
    models=list(KINDS)+(['base','noloss'] if run.startswith('seed-') else [])
    jobs=[]
    for t,r in zip(tests,items,strict=True):
        if label in ('h1','h2','h3'):
            assert r['split']==label
            r['split']=t['split']
        else:
            assert r['split']==t.get('change',t['split'])
        assert all(r[k]==t[k] for k in ('id','sig','task'))
        r['body']=t['body']
        for k in models:
            check_output(c,r[k],r['sig'])
            if k in ('late','noloss') and run not in ('off','prior'):
                from labels34 import VOCABS
                assert all(type(i) is int and 0<=i<len(v) for i,v in zip(r[k]['plan'],VOCABS,strict=True))
            jobs.append((r[k]['code'],t['tests']))
    scores=grade(cmd,jobs)
    for i,(score,(_,cases)) in enumerate(zip(scores,jobs,strict=True)):
        j,k=divmod(i,len(models))
        describe(items[j][models[k]],items[j]['sig'],len(cases),score)
    summary=stats(items,models)
    with (out/source.name).open('x') as f:
        for r in items:
            print(json.dumps(r),file=f)
    with (out/(source.stem+'.json')).open('x') as f:
        json.dump(dict(sha256=digest(source),suite=digest(root/(label+'.jsonl')),
                       harness=PROTOCOL['holdout']['harness_sha256'],results=summary),f,indent=2)
    print(run,models,{key:[v[k]['ok'] for k in models] for key,v in summary.items()},flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('suites',help='comma separated labels')
    p.add_argument('runs',nargs='*')
    a=p.parse_args()
    d=a.root
    assert digest(d/'data/manifest.json')==P['train_manifest']
    assert digest(d/'data/vocab.json')==json.loads((d/'data/manifest.json').read_text())['hashes']['vocab.json']
    out=d/'scores'
    out.mkdir(exist_ok=True)
    c=codec(d/'data')
    cmd=sandbox()
    for label in a.suites.split(','):
        tests=suite(d,label)
        references(cmd,tests)
        if label=='traffic32':
            observed,summary=traffic(cmd,c,tests,d)
            with (out/'timed.json').open('x') as f:
                json.dump(observed,f)
            with (out/'timed-summary.json').open('x') as f:
                json.dump(summary,f,indent=2)
            print(summary)
        else:
            for run in a.runs:
                score(cmd,d,label,run,tests,c,out)


if __name__=='__main__':
    main()
