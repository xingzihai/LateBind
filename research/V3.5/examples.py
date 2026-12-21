from pathlib import Path as P
import sys,json
sys.path.insert(0,str(P('LateBind-Coder-V3').resolve()))
from grade34 import sandbox,grade,rows
cmd=sandbox();samples=[]
for tag in ['seed-2711','seed-2712','seed-2713']:
 tasks=rows(P('suites/novel34.jsonl'))
 def scores(g):return rows(P('received')/g/'scores'/(tag+'-novel34.jsonl'))
 for a,g,b,h in [('late','A','base','A'),('late','A','transformer','A'),('R','B','late','A'),('late','M','late','F')]:
  x,y=scores(g),scores(h)
  for rev in [False,True]:
   for t,u,v in zip(tasks,x,y,strict=True):
    assert u['task']==v['task']==t['task']
    if bool(u[a]['ok'])!=rev and bool(v[b]['ok'])==rev:
     wrong=v[b] if not rev else u[a]
     res=grade(cmd,[(wrong['code'],[test]) for test in t['tests']])
     failed=[(q,r) for q,r in zip(t['tests'],res) if r[0]!='pass']
     if not failed:continue
     samples.append(dict(seed=tag,task=t,left=g+'.'+a,right=h+'.'+b,u=u[a],v=v[b],failures=failed))
     break
with open('samples.jsonl','w') as out:
 for r in samples:print(json.dumps(r),file=out)
print(len(samples))
