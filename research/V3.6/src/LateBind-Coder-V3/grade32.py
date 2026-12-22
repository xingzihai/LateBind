"""Grade original V3.2 token streams only through the frozen offline worker."""
import argparse
import ast
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

from binding32 import codec, names
from grade import sandbox, grade, digest, summarize, PROTOCOL
from audit import KINDS

P32=json.loads(Path(__file__).with_name('protocol32.json').read_text())
# Additional V2 regressions, not used for the training gate or checkpoint selection.
P32['suite']['legacy32']='b4ea9cab15ac21251d9b66465ba81f223d2ca454c13b51d80a22615c03e37e7d'


def rows(p):
    return list(map(json.loads,p.read_text().splitlines()))


def unpack(root, label):
    p=root/(label+'.jsonl')
    if digest(p)!=P32['suite'][label]:
        raise ValueError('Suite differs from protocol')
    tasks=rows(p)
    return [dict(r,split=r['group']) for r in tasks] if label=='h1' else tasks


def references(cmd, tasks):
    ref=grade(cmd,[(r['sig']+'\n'+r['body'],r['tests']) for r in tasks])
    for (tag,n),r in zip(ref,tasks,strict=True):
        if tag=='TimeoutError':
            (tag,n),=grade(cmd,[(r['sig']+'\n'+r['body'],r['tests'])])
        if tag!='pass' or n!=len(r['tests']):
            raise RuntimeError((r['id'],tag,n))
    print('Verified references',len(tasks),sum(len(r['tests']) for r in tasks),flush=True)


def describe(r, sig, n, score):
    reason, passed=score
    r.update(reason=reason,passed=passed,cases=n,ok=reason=='pass' and passed==n)
    try:
        tree=ast.parse(r['code'])
        compile(tree,'<syntax only>','exec')
        reads={node.id for node in ast.walk(tree) if isinstance(node,ast.Name) and isinstance(node.ctx,ast.Load)}
        r.update(parsed=True,reads_all=set(names(sig)) <= reads)
    except (ValueError,RecursionError,SyntaxError):
        r.update(parsed=False,reads_all=False)


def check_output(c, item, sig):
    ids=item['tokens']
    if len(ids)>128 or not all(type(x) is int and 0<=x<2444 and x!=4 for x in ids):
        raise ValueError('Invalid prediction')
    if item['code']!=sig+'\n'+c.decode(ids,sig):
        raise ValueError('Output was modified')
    if 'symbolic' in item and item['symbolic']!=c.decode(ids,sig,symbolic=True):
        raise ValueError('Pointer mismatch')


def score(cmd,c,tests,p):
    results=rows(p)
    jobs=[]
    for task,r in zip(tests,results,strict=True):
        if (any(task[k]!=r[k] for k in ('id','task','sig')) or
            task.get('change',task['split'])!=r['split']):
            raise ValueError('Mismatched prompt')
        r['body']=task['body']
        for k in KINDS:
            check_output(c,r[k],task['sig'])
            jobs.append((r[k]['code'],task['tests']))
    ratings=grade(cmd,jobs)
    for i,s in enumerate(ratings):
        row=results[i//2]
        describe(row[KINDS[i%2]],row['sig'],len(jobs[i][1]),s)
    summary=summarize(results)
    for key,block in summary.items():
        for k in KINDS:
            for metric in ['parsed','reads_all']:
                block[k][metric]=sum(r[k][metric] for r in results if r['split']==key)
    return results,summary


def traffic(cmd,c,tests,root):
    runs=json.loads((root/'speed32/traffic.json').read_text())
    rates=defaultdict(list)
    assert len(runs)==12
    for trial in runs:
        jobs=[]
        assert trial['prompt_ids']==[r['id'] for r in tests]
        for t,r in zip(tests,trial['answers'],strict=True):
            check_output(c,r,t['sig'])
            jobs.append((r['code'],t['tests']))
        ok=0
        for item,task,s in zip(trial['answers'],tests,grade(cmd,jobs),strict=True):
            describe(item,task['sig'],len(task['tests']),s)
            ok+=item['ok']
        rates[trial['name']].append((ok,ok/trial['seconds']))
    for k in KINDS:
        assert len(rates[k])==6
    return runs,{k:dict(ok=[x[0] for x in vals],correct_per_s=median(x[1] for x in vals))
                 for k,vals in rates.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('label',choices=P32['suite'])
    p.add_argument('runs',nargs='*')
    a=p.parse_args()
    tasks=unpack(a.root,a.label)
    meta=a.root/'data/manifest.json'
    assert digest(meta)==P32['train_manifest']
    assert digest(a.root/'data/vocab.json')==json.loads(meta.read_text())['hashes']['vocab.json']
    c=codec(a.root/'data')
    cmd=sandbox()
    references(cmd,tasks)
    folder=a.root/'scores'
    folder.mkdir(exist_ok=True)
    if a.label=='traffic32':
        observed,summary=traffic(cmd,c,tasks,a.root)
        with (folder/'timed.json').open('x') as f:
            json.dump(observed,f)
        with (folder/'timed-summary.json').open('x') as f:
            json.dump(summary,f,indent=2)
        print(summary)
        return
    for run in a.runs:
        path=a.root/(run+'-'+a.label+'.jsonl')
        results,summary=score(cmd,c,tasks,path)
        with (folder/path.name).open('x') as f:
            for r in results:
                print(json.dumps(r),file=f)
        with (folder/(path.stem+'.json')).open('x') as f:
            json.dump(dict(sha256=digest(path),suite=P32['suite'][a.label],
                           harness=PROTOCOL['holdout']['harness_sha256'],results=summary),f,indent=2)
        print(run,{k:[v[m]['ok'] for m in KINDS] for k,v in summary.items()},flush=True)


if __name__=='__main__':
    main()
