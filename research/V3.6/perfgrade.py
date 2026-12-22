import sys,json,csv,statistics as st,math
from pathlib import Path as P
sys.path.insert(0,str(P('repo/LateBind-Coder-V3').resolve()))
from grade34 import sandbox,grade,check_output,rows,codec,suite
cmd=sandbox();d=P('repo/research/V3.5/received/F')
c=codec(d/'data');tasks=suite(d,'novel34')
out=[]
for p in sorted(P('perf').glob('*.jsonl')):
 runs=rows(p);assert len(runs)==72
 cache={};checks=[];first={}
 for kind,n,length in dict.fromkeys((r['kind'],r['batch'],r.get('length')) for r in runs):
  group=[r for r in runs if (r['kind'],r['batch'],r.get('length'))==(kind,n,length)]
  assert len(group)==6
  seed,a=p.stem.split('-')
  root=d if a=='noloss' else P('runs')/(('SF' if a in ['S','Taux'] else 'PF')+seed[-2:])
  assert all(r['sha256']==json.load(open(root/('seed-'+seed)/'summary.json'))['sha256'][a+'.pt'] for r in group)
  z=dict(arm=a,kind=kind,batch=n,length=length,seed=seed,repeat=6,device=group[0]['device'],peak_MiB=max(r['peak'] for r in group)/2**20,prefill_ms=st.median(r['prefill_ms']/r.get('prefills',1) for r in group))
  if kind!='fixed':
   trial=[pred for r in group for pred in r['answers']]
   missing={};keys=[];changed=0
   for pred in trial:
    ix=pred['index']%128;t=tasks[ix]
    check_output(c,pred,t['sig'])
    changed+=first.setdefault(ix,pred['tokens'])!=pred['tokens']
    k=(ix,pred['code']);keys.append(k)
    if k not in cache:missing[k]=(k[1],t['tests'])
   if missing:cache.update(zip(missing,grade(cmd,list(missing.values())),strict=True))
   scores=[cache[k] for k in keys]
   checks.append(dict(kind=kind,batch=n,scores=scores))
   ok=sum(res=='pass' and num==len(tasks[ix]['tests']) for (ix,_),(res,num) in zip(keys,scores))
   sec=sum(r['seconds'] for r in group)
   lens=[len(x['tokens']) for x in trial]
   z.update(correct=ok,n=len(trial),correct_s=ok/sec,requests_s=len(trial)/sec,ttft_ms=st.median(x['ttft_ms'] for x in trial),tps=sum(lens)/sec,eos=sum(x['eos'] for x in trial),diff_from_first=changed)
   for name,vals in [('ms',[x['ms'] for x in trial]),('len',lens)]:
    for i in [50,95,99]:z[f'p{i}_{name}']=sorted(vals)[math.ceil(len(vals)*i/100)-1]
  else:
   for k in ['tps','ms_per_step','cache_bytes_per_session']:z[k]=st.median(r[k] for r in group)
  out.append(z)
 json.dump(checks,open('perf/'+p.stem+'-checks.json','w'))
with open('performance.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)));w.writeheader();w.writerows(out)
