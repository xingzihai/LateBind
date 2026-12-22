"""Run with python -ISB. Always probe bwrap before grading."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from grade import sandbox,grade
from grade32 import describe,check_output
from binding32 import codec
def isolated():
    cmd=sandbox()
    return cmd[:-2]+['-c','import resource,runpy,sys; resource.setrlimit(resource.RLIMIT_NPROC,(0,0));sys.argv=["/harness.py","--worker"];runpy.run_path("/harness.py",run_name="__main__")']
def verify(root):
    from scope import render
    cmd=isolated()
    out={}
    for split,meta in read(HERE/'splits.json').items():
        f=root/(split+'.jsonl')
        assert sha(f)==meta['sha256']
        jobs=[]
        for i,r in enumerate(rows(f)):
            if i%8>=2:continue
            for style in ('local','inline','comp'):
                for flip in (0,1):
                    jobs.append((r['sig']+'\n'+render(r['rule'],r['version']^flip,style),r['tests']))
        scores=grade(cmd,jobs)
        for j,((tag,n),(_,tests)) in enumerate(zip(scores,jobs,strict=True)):
            assert (tag=='wrong' and n<len(tests)) if j%2 else (tag=='pass' and n==len(tests)),(split,j,tag,n)
        out[split]=dict(positive=len(scores)//2,opposite_fails=len(scores)//2)
        print(split,out[split],flush=True)
    dump('verified.json',out)
if __name__=='__main__' and sys.argv[1]=='verify':verify(P(sys.argv[2]))

def score(raw,sets,target):
    cmd=isolated()
    c=codec(sets.parent/'data')
    target.mkdir(exist_ok=True)
    for f in sorted(raw.glob('*.jsonl')):
        dest=target/f.name
        if dest.exists():continue
        label=f.stem.split('-')[-1]
        path=(OLD.parent/'V3.5/received/M/novel34.jsonl') if label=='novel34' else sets/(label+'.jsonl')
        if label!='novel34':assert sha(path)==read(HERE/'splits.json')[label]['sha256']
        tasks=list(rows(path))
        if label=='train':tasks=tasks[:256]
        answers=list(rows(f))
        jobs=[]
        for r,q in zip(answers,tasks,strict=True):
            assert (r['id'],r['split'])==(q['id'],q['split'])
            check_output(c,r,q['sig'])
            jobs.append((r['code'],q['tests']))
        grades=grade(cmd,jobs)
        # Only ask for individual scores for failed runs, never execute on host.
        pending={}
        for i,(r,q,res) in enumerate(zip(answers,tasks,grades,strict=True)):
            describe(r,q['sig'],len(q['tests']),res)
            if not r['ok']:
                if res[0] in ('syntax','restricted','worker_limit'):r['failure']=res[0]
                else:pending[i]=0
        while pending:
            block=[(i,k) for i,j in pending.items() for k in range(j,min(j+3,len(tasks[i]['tests'])))]
            singles=[(answers[i]['code'],[tasks[i]['tests'][j]]) for i,j in block]
            for (i,j),res in zip(block,grade(cmd,singles),strict=True):
                if res[0]!='pass':answers[i].setdefault('failure',j)
            pending={i:j+3 for i,j in pending.items() if 'failure' not in answers[i] and j+3<len(tasks[i]['tests'])}
        for r in answers:
            if not r['ok']:r.setdefault('failure','batch_only')
        write(dest.with_suffix('.part'),answers)
        dest.with_suffix('.part').rename(dest)
        print(dest.name,sum(r['ok'] for r in answers),len(answers),flush=True)
if __name__=='__main__' and sys.argv[1]=='score':score(*map(P,sys.argv[2:]))
