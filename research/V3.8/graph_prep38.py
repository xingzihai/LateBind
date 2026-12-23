"""Calibrate a fixed set of 100 batches after capture, without changing optimizer semantics."""
from graph38 import Replay,configure
from train38 import stream
from run38 import *

def calibrate(k,data):
    m=make(k,3800,'cuda')
    opt=optimizer(m)
    replay=Replay(m,opt)
    torch.cuda.reset_peak_memory_stats()
    seconds=[]
    n=0
    for i in range(2):
        for j,(x,y) in enumerate(data):
            g=gain(k,j/100) if k.startswith('C') else 0.
            t=time.monotonic()
            ce,gn=replay(x.cuda(),y.cuda(),.0001,g)
            if i:
                seconds.append(time.monotonic()-t)
                n+=int(x.count_nonzero())
    summary=dict(arm=k,seconds=seconds,tps=n/sum(seconds),shapes=len(replay.recs),peak=torch.cuda.max_memory_allocated())
    print(k,summary['tps'],summary['shapes'],summary['peak'],flush=True)
    dump('graph-calibration-'+k+'.json',summary)

if __name__=='__main__':
    configure()
    sample=stream(3800,'D1')
    data=[];seen=new=0
    for i in range(100):
        s,x,y,_,_=sample(i,seen,new)
        data.append((x,y))
        n=int(x.count_nonzero())
        seen+=n
        if s=='scope':new+=n
    for k in sys.argv[1:]:calibrate(k,data)
