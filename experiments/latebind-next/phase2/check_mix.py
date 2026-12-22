import itertools
from mixture import *
from shortcuts import OUT,REPORT
from common import write

class Mini:
    def encode(self,x): return [8+ord(t)%16 for t in x]

def check():
    rng=np.random.default_rng(80)
    M=rng.uniform(.001,.1,(2,6,4))
    for i in range(2):
        for j in range(6): M[i,j,6-j:]=0
    loss,adj=latent(M,[6,6])
    def exact(row,t):
        if t==6: return 1.
        return sum(row[t,l-1]*exact(row,t+l) for l in range(1,min(4,6-t)+1))
    assert np.isclose(loss,-sum(np.log(exact(x,0)) for x in M))
    rows=[dict(text=t,q='B',a=a) for t,a in [('ABCABC','ABC'),('DEF','DF'),('XYZ','Z'),('AA','信息不足')]]
    cfg=dict(CFG,width=8,layers=2,vocab=24,heads=2,ff=16)
    result={}
    for mode in ('read','post','attention'):
        for head in HEADS:
            batch=pack(Mini(),rows,head)
            w=init_model(mode,11,cfg,np.float64)
            val,n,grads=objective(w,mode,batch,head,cfg)
            errors=[]
            for name,g in grads.items():
                for i in [np.argmax(abs(g)),rng.integers(g.size)]:
                    old=w[name].flat[i]
                    def at(sign):
                        w[name].flat[i]=old+1e-6*sign
                        return objective(w,mode,batch,head,cfg,False)[0]
                    estimate=(at(1)-at(-1))/2e-6
                    w[name].flat[i]=old
                    errors.append(abs(g.flat[i]-estimate)/max(1,abs(estimate)))
            assert max(errors)<1e-5,(mode,head,max(errors))
            result[mode+'-'+head]=dict(coordinates=len(errors),error=float(max(errors)))
    write(REPORT/'mix-check.json',result)
    print(max(r['error'] for r in result.values()))
if __name__=='__main__': check()
