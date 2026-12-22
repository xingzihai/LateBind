"""Extension to the locked seed-11 matrix. Invoke after the primary run."""
import argparse,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from shortcuts import OUT,REPORT,ROOT
from mixture import HEADS

REPS=[('read',h,s) for s in (23,47) for h in ('span','extract','generate','token')]
ALL=[('read',h,11) for h in HEADS]+[(m,'span',11) for m in ('post','multi','attention')]+REPS

def run(job):
    m,h,s=job
    stem=f'mix-{m}-{h}-{s}'
    if args.task=='replicate':
        cmds=[['bash','phase2/run_mix.sh',m,h,str(s)]]
    else:
        cmds=[]
    if args.task!='replicate':
        cmds.append([sys.executable,'phase2/mix_eval.py',m,h,'--seed',str(s),'--split','confirm'])
    for cmd in cmds:
        print('starting',*cmd,flush=True)
        subprocess.run(cmd,cwd=ROOT,check=True)
    print('finished',stem,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['replicate','confirm'])
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed',type=int,choices=[23,47])
    args=parser.parse_args()
    jobs=REPS if args.task=='replicate' else ALL
    if args.seed: jobs=[j for j in jobs if j[2]==args.seed]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,jobs))
