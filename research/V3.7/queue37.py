"""Single-GPU sequential runner, absolute end supplied by operator."""
from common import *
import subprocess as sp,time,shutil,fcntl
deadline=int(sys.argv[1])
lock=open('queue.lock','a')
fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
assert read('gate.json').keys()=={'P1','O','mix'}
assert sha('train.jsonl')==read(HERE/'splits.json')['train']['sha256']
for phase in ['P1','O','mix']:
    for seed in [3711,3712,3713]:
        job=f'{phase}-{seed}'
        d=P('runs')/job
        if (d/'summary.json').exists():continue
        if time.time()>deadline-4800 or P('STOP').exists():sys.exit('time or operator stop')
        if sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip():sys.exit('occupied')
        cmd=[sys.executable,'-Bu',str(HERE/'train37.py'),phase,str(seed),str(d),str(100000000 if phase=='P1' else 40000000)]
        with open('logs/'+job,'a') as log:
            p=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT)
            print(json.dumps(dict(job=job,time=time.time(),event='start')),flush=True)
            while p.poll() is None:
                try:p.wait(timeout=30)
                except sp.TimeoutExpired:
                    obs=sp.check_output(['nvidia-smi','--query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw,ecc.errors.uncorrected.volatile.total','--format=csv,noheader,nounits'],text=True).strip()
                    print(json.dumps(dict(job=job,time=time.time(),gpu=obs)),flush=True)
                    if time.time()>deadline-2400 or P('STOP').exists() or int(obs.split(',')[0])>=87 or int(obs.split(',')[-1]) or shutil.disk_usage('.').free<4e9:
                        p.terminate();p.wait()
            print(json.dumps(dict(job=job,time=time.time(),rc=p.returncode)),flush=True)
            assert p.returncode==0 and (d/'summary.json').exists()
