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
