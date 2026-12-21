from pathlib import Path as P
import json,sys
sys.path.insert(0,'LateBind-Coder-V3')
from grade34 import sandbox,grade,describe,check_output,codec,rows
root=P('interventions')
c=codec('runs/v34-100m/data')
tasks={(r['id'],r['split']):r for r in rows(P('suites/novel34.jsonl'))}
cmd=sandbox()
summary={}
for k in ['native','own','perm','third','numbers','ops','plans','original','joint']:
 data=rows(root/(k+'.jsonl'))
 jobs=[]
 for r in data:
  t=tasks[r['id'],r['split']]
  assert t['sig']==r['sig'] and t['task']==r['task']
  check_output(c,r['late'],r['sig'])
  jobs.append((r['late']['code'],t['tests']))
 for r,(_,tests),res in zip(data,jobs,grade(cmd,jobs),strict=True):describe(r['late'],r['sig'],len(tests),res)
 if k=='native':base=data
 results=[]
 for a,b in zip(base,data,strict=True):
  assert (a['id'],a['split'])==(b['id'],b['split'])
  b['changed']=a['late']['tokens']!=b['late']['tokens']
  b['effect']=int(b['late']['ok'])-int(a['late']['ok'])
  if k=='own':assert not b['changed']
 for split in ['ask34','math34']:
  for mod in [0,1]:
   z=[r for r in data if r['split']==split and r['mod']==mod]
   results.append(dict(split=split,mod=mod,n=len(z),ok=sum(r['late']['ok'] for r in z),changed=sum(r['changed'] for r in z),gain=[r['id'] for r in z if r['effect']==1],loss=[r['id'] for r in z if r['effect']==-1],first_max=max(r['first_max'] for r in z)))
 summary[k]=results
 with (root/(k+'-scored.jsonl')).open('x') as f:
  for r in data:print(json.dumps(r),file=f)
(root/'summary.json').write_text(json.dumps(summary,indent=2))
