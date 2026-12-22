"""Run from V3.7 with a private work path and operator-provided SSH alias."""
import os,subprocess as sp,time,sys
from pathlib import Path as P
root=P(sys.argv[1]).resolve()
host=os.environ['LB_HOST']
def get(name,path):
    sp.run(['rsync','-a','--timeout=240',host+':LateBind/study37/'+name,str(path)],check=True)
for phase in ('P1','O','mix'):
    for seed in (3711,3712,3713):
        job=f'{phase}-{seed}'
        if (root/'packages'/(job+'.json')).exists():continue
        d=root/'runs'/job
        d.mkdir(exist_ok=True,parents=True)
        while True:
            if time.time()>int(sys.argv[2]):sys.exit('deadline')
            get('queue.jsonl',root)
            from common import rows
            log=list(rows(root/'queue.jsonl'))
            done=[r for r in log if r['job']==job and 'rc' in r]
            if done and done[-1]['rc']==0:break
            if log[-1].get('rc',0)!=0 or time.time()-log[-1]['time']>240:sys.exit('check queue')
            time.sleep(120)
        get('runs/'+job+'/',d)
        sp.run([sys.executable,'-Bu','package37.py',root/'runs',root/'packages'],check=True)
get('queue.jsonl',P('.'))
