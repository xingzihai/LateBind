"""Find counterexamples using only the isolated equality harness and frozen tasks.
Selection is descriptive, never included in scoring or in choice of endpoints.
"""
import sys
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from judge38 import *

def examples(dest):
    cmd=isolated()
    tasks=questions('confirm')
    out=[]
    for b in (8000000,40000000):
        selected=set()
        for seed in (3811,3812,3813):
            def get(k):
                p=P('outputs')/f'{b}-D1-{seed}-{k}'/'scored/confirm-normal.jsonl'
                return list(rows(p))
            cr,c2=get('CR'),get('C2')
            candidates=[]
            jobs=[]
            for i in range(0,len(tasks),2):
                a,bq=tasks[i:i+2]
                ids=[a['id'],bq['id']]
                assert [r['id'] for r in cr[i:i+2]]==[r['id'] for r in c2[i:i+2]]==ids
                x,y=(all(e['ok'] for e in data[i:i+2]) for data in (cr,c2))
                if x and y:continue
                tag=('new' if a['panel'].startswith('new') else a['panel'],'CR' if x else 'C2' if y else 'neither')
                if tag in selected:continue
                left,right=min(((l,r) for l,r in zip(a['tests'],bq['tests'],strict=True) if l!=r),key=lambda pair:len(pair[0][0]))
                assert left[0]==right[0]
                programs=cr[i:i+2]+c2[i:i+2]
                candidates.append((tag,i,left,right,programs))
                for p in programs:jobs.extend((p['code'],[t]) for t in (left,right))

            if not jobs:continue
            scores=list(map(tuple,grade(cmd,jobs)))
            for j,(tag,i,left,right,programs) in enumerate(candidates):
                if tag in selected:continue
                obs=[]
                for k in range(4):
                    res=scores[j*8+2*k:j*8+2*k+2]
                    if sorted(res)!=[('pass',1),('wrong',0)]:break
                    obs.append((left,right)[res.index(('pass',1))][1])
                if len(obs)!=4:continue
                expected=[left[1],right[1]]
                if any((obs[k*2:k*2+2]==expected)!=all(r['ok'] for r in programs[k*2:k*2+2]) for k in (0,1)):continue
                selected.add(tag)
                out.append(dict(budget=b,seed=seed,panel=tag[0],both_pass=tag[1],args=left[0],
                                directions=[dict(id=tasks[i+k]['id'],task=tasks[i+k]['task'],expected=expected[k],
                                    **{arm:dict(code=programs[n+k]['code'],observed=obs[n+k],full_pass=programs[n+k]['ok'])
                                       for n,arm in [(0,'CR'),(2,'C2')]}) for k in (0,1)]))
        print(b,sorted(selected))
    assert out
    write(dest,out)
if __name__=='__main__':examples(P(sys.argv[1]))
