"""Fill spare CPU slots with development work. No access to confirmation questions."""
from eval5 import *
from concurrent.futures import wait,FIRST_COMPLETED
def pipeline():
    start=time.time()
    jobs=[(n,i) for n in NAMES for i in range(128,info(n)[3]+1,128)]
    active={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        while jobs or active:
            for f in list(active):
                if f.done():f.result();active.pop(f)
            training=sum(not (OUT/n/'done.json').exists() for n in NAMES)
            budget=max(1,8-min(8,training))
            for n,i in list(jobs):
                if len(active)>=budget:break
                if n in active.values():continue
                path=OUT/n/'curve.json'
                if not path.exists() or len(readj(path))<i:continue
                if i==info(n)[3] and not (OUT/n/'done.json').exists():continue
                if not (CACHE/n/f'w{i}.npz').exists():continue
                fit=OUT/n/'fit.json'
                if not fit.exists() or str(i) not in readj(fit):
                    f=pool.submit(worker,n,i,'dev');active[f]=n
                jobs.remove((n,i))
            if jobs or active:
                if not active:time.sleep(10)
                else:wait(active,timeout=10,return_when=FIRST_COMPLETED)
    print('development complete',flush=True)
    write(OUT/'dev-clock.json',dict(start=start,end=time.time()))
if __name__=='__main__':pipeline()
