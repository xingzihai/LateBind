"""Serial or bounded CPU subprocess pool. No service or accelerator use."""
from fit3 import MAIN,PLUS,CARM,REORDER,SEED,CORE,OUT,DIR
from concurrent.futures import ThreadPoolExecutor
import argparse,subprocess,sys,os,time

def run(name):
    cmd=[sys.executable,'-u',str(DIR/('fit3.py' if args.kind=='train' else 'score3.py')),name]
    if args.kind=='train': cmd+=['--every',str(args.every)]
    else: cmd+=[args.kind]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    print('start',name,flush=True)
    with (OUT/f'{name}.{args.kind}.log').open('a') as f:
        subprocess.run(cmd,check=True,env=env,stdout=f,stderr=subprocess.STDOUT)
    print('done',name,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['train','dev','confirm'])
    p.add_argument('models',nargs='+')
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--every',type=int,default=32)
    args=p.parse_args()
    names=[]
    for s in args.models:
        names.extend(dict(main=MAIN,extra=PLUS,repeat=REORDER,c=CARM).get(s,[s]))
    assert len(set(names))==len(names) and 1<=args.workers<=8
    with ThreadPoolExecutor(max_workers=args.workers) as pool: list(pool.map(run,names))
