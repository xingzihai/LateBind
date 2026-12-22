from pathlib import Path as P
import json
rows=lambda p:[json.loads(t) for t in p.open()]
tasks=rows(P('repo/research/V3.5/received/A/novel34.jsonl'))
out=[];used=set()
for arm,other in [('pre9','base'),('pre17','late'),('S','transformer'),('Taux','late')]:
 for a,b in [(1,0),(0,1),(1,1),(0,0)]:
  for p in sorted(P('scores').glob(('P' if arm.startswith('pre') else 'S')+'???/*novel34.jsonl')):
   for i,(t,r) in enumerate(zip(tasks,rows(p),strict=True)):
    if i in used or (r[arm]['ok'],r[other]['ok'])!=(a,b):continue
    assert t['task']==r['task']
    used.add(i)
    out.append(dict(job=p.parent.name,index=i,task=t,left=arm,right=other,outputs={x:r[x] for x in (arm,other)}))
    break
   else:continue
   break
with open('samples.jsonl','w') as f:
 for r in out:print(json.dumps(r),file=f)
with open('repo/research/V3.6/SAMPLES.md','w') as f:
 print('# 生成对读\n\n按作业和行号顺序为每个比较选取四种胜负的首次未选行。仅解释现象。测试及判分全量见 [样本](samples.jsonl)。',file=f)
 fence=chr(96)*3
 for r in out:
  t=r['task'];print('\n##',r['job'],t['id'],t['split'],'\n\n'+t['task'],file=f)
  for x,y in r['outputs'].items():
   print('\n',x,y['reason'],str(y['passed'])+'/'+str(y['cases']),'EOS',y['eos'],'\n\n'+fence+'python\n'+y['code']+'\n'+fence,file=f)
  print('\n参考实现\n\n'+fence+'python\n'+t['sig']+'\n'+t['body']+'\n'+fence,file=f)
