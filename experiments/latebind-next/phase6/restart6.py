"""Restart after loss of the prior worker. Keep the published protocol and parameters."""
from train6 import *
def preflight():
    pool(1)
    c=codec()
    b,y,rows=validate(c,data4.build('train'))
    S=state(89)
    r=rows[:64]
    assert ids(S)==ids(state(89))
    assert np.array_equal(shared(S[0],c,[x[:2] for x in r],2),scores(S[0],'read','mean',c,r))
    old=readj(REP/'smoke.json')['first16']
    t=time.time()
    h=[]
    for i,x in enumerate(plan(1,1,0)[:16],1):
        z=advance(S,*batch(b,y,x),i,512)
        for k in ('lr','batch','loss','gn','positions','labels'):
            assert z[k]==old[i-1][k],(i,k,z[k],old[i-1][k])
        h.append(z)
    verify_lock()
    write(REP/'rebuild.json',dict(head='e594f20923f12c4e0251f5a27774e94c6ef83fef',seed=89,
          steps=len(h),identical=True,seconds=time.time()-t,peak=max(r['peak_kib'] for r in h)))
if __name__=='__main__':preflight()
