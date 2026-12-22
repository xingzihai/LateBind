"""Deduplicate identical code only for grading, retaining every timed request."""
import sys,statistics as st
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from judge import isolated,check_output,codec,grade
from tail37 import *
import csv
from collections import defaultdict

def process(files):
    tasks=list(rows(OLD.parent/'V3.5/received/M/novel34.jsonl'))
    c=codec(OLD.parent/'V3.5/received/M/data')
    cmd=isolated()
    out=[]
    for f in files:
        cache={};first={}
        group,s,k=f.stem.split('-')
        h=read(OLD/'runs'/('S'+group+s[-2:])/('seed-'+s)/'summary.json')['sha256'][k+'.pt']
        groups=defaultdict(list)
        for r in rows(f):
            assert r['sha256']==h
            groups[r['mode'],r['batch']].append(r)
        checks=[]
        for (mode,b),trials in groups.items():
            meta=dict(group=group,seed=s,arm=k,mode=mode,batch=b,repetitions=len(trials),
                      peak_MiB=max(r['peak'] for r in trials)/2**20,
                      prefill_ms=st.median(r['prefill_ms']/r.get('prefills',1) for r in trials))
            if mode=='fixed':
                out.append(dict(**meta,tps=st.median(r['tps'] for r in trials),step_ms=st.median(r['ms_per_step'] for r in trials)))
                continue
            jobs={}
            for r in trials:
                for x in r['answers']:
                    i=x['task_index'];t=tasks[i]
                    check_output(c,x,t['sig'])
                    x['different']=x['tokens']!=first.setdefault(i,x['tokens'])
                    key=i,x['code']
                    if key not in cache:jobs[key]=(x['code'],t['tests'])
            cache.update(zip(jobs,grade(cmd,list(jobs.values())),strict=True))
            for r in trials:
                scores=[]
                for x in r['answers']:
                    i=x['task_index']
                    score=cache[i,x['code']]
                    x['ok']=score[0]=='pass' and score[1]==len(tasks[i]['tests'])
                    x['end']=x['arrival']+x['ms']/1000
                    scores.append(score)
                checks.append(dict(mode=mode,batch=b,rep=r['rep'],scores=scores))
            def record(block,sec,scope,drain):
                lens=[len(x['tokens']) for x in block]
                val=dict(**meta,window=scope,seconds=sec,n=len(lens),ok=sum(x['ok'] for x in block),
                         eos=sum(x['eos'] for x in block),over64=sum(x>64 for x in lens)/len(lens),
                         tps=sum(lens)/sec,requests_s=len(lens)/sec,drain_share=drain,
                         changed=sum(x['different'] for x in block))
                val.update(correct_s=val['ok']/sec,error_rate=1-val['ok']/val['n'])
                for key,vs in [('len',lens),('ms',[x['ms'] for x in block]),('ttft',[x['ttft_ms'] for x in block]),
                    ('wait',[x['arrival']*1000 for x in block]),('total',[x['end']*1000 for x in block])]:
                    for p in (50,95,99,100):val[f'p{p}_{key}']=pct(vs,p)
                out.append(val)
            total=sum(r['seconds'] for r in trials)
            drain=1-sum(pct([x['end'] for x in r['answers']],99) for r in trials)/total
            record([x for r in trials for x in r['answers']],total,'all',drain)
            if mode=='long':
                sec=0;block=[]
                for r in trials:
                    a=sorted(r['answers'],key=lambda x:x['end'])
                    j=len(a)//4
                    block.extend(a[j:3*j]);sec+=a[3*j-1]['end']-a[j-1]['end']
                record(block,sec,'middle',None)
        dump(f.with_suffix('.json'),checks)
        print(f,flush=True)
    with open('performance.csv','w') as o:
        w=csv.DictWriter(o,fieldnames=list(dict.fromkeys(k for r in out for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(out)
if __name__=='__main__':process(sorted(P('perf').glob('*.jsonl')))
