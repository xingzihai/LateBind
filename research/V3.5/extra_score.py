import sys,json,csv,statistics as st,math
from pathlib import Path as P
sys.path.insert(0,str(P('LateBind-Coder-V3').resolve()))
from grade34 import sandbox,grade,check_output,rows,codec,suite
cmd=sandbox()
c=codec(P('received/A/data'))
tasks=suite(P('received/A'),'novel34')
out=[]
for p in sorted(P('perf'+sys.argv[1]).glob('*.jsonl')):
 runs=rows(p)
 for kind,n,length in dict.fromkeys((r['kind'],r['batch'],r.get('length')) for r in runs):
  group=[r for r in runs if (r['kind'],r['batch'],r.get('length'))==(kind,n,length)]
  assert len(group)==6
  a=p.stem
  d=P('received')/('B' if a in ['S','R'] else 'A')/('seed-'+sys.argv[1])
  assert all(r['sha256']==json.load(open(d/'summary.json'))['sha256'][a+'.pt'] for r in group)
  z=dict(arm=a,kind=kind,batch=n,length=length,seed=int(sys.argv[1]),repeat=6,device=group[0]['device'],peak_MiB=st.median(r['peak'] for r in group)/2**20)
  if kind=='mixed':
   scores=[]
   for r in group:
    jobs=[]
    assert r['prompt_ids']==[t['id'] for t in tasks]
    for pred,t in zip(r['answers'],tasks,strict=True):
     check_output(c,pred,t['sig'])
     jobs.append((pred['code'],t['tests']))
    trials=grade(cmd,jobs)
    scores.append(trials)
   json.dump(scores,open('perf'+sys.argv[1]+'/'+a+'-checks.json','w'))
   lat=sorted(x for r in group for x in r['latencies'])
   ok=sum(result=='pass' and num==len(t['tests']) for trial in scores for (result,num),t in zip(trial,tasks))
   z.update(correct=ok,n=len(lat),correct_s=ok/sum(r['seconds'] for r in group),requests_s=len(lat)/sum(r['seconds'] for r in group),ttft_ms=st.median(r['ttft_ms'] for r in group),**{f'p{i}_ms':lat[math.ceil(len(lat)*i/100)-1] for i in [50,95,99]})
  else:
   for k in ['tps','prefill_ms','ms_per_step','cache_bytes_per_session']:z[k]=st.median(r[k] for r in group)
  out.append(z)
with open('performance'+sys.argv[1]+'.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)));w.writeheader();w.writerows(out)
