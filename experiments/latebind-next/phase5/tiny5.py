"""Controlled diagnostic; repeated questions, never a replacement endpoint."""
from train5 import *
from fit3 import probe
def test():
    rows=data4.build('train')
    # Independent small debug sample with held-out initialization.
    b,y,rows=prepare_rows('P0',True)
    S=state(71)
    hist=[]
    idx=list(range(256));random.Random(331).shuffle(idx)
    t=time.time()
    for i in range(128):
        z=idx[i%4*64:(i%4+1)*64]
        hist.append(advance(S,tuple(x[z] for x in b),y[z],i+1,128))
        if (i+1)%16==0:print(i+1,hist[-1]['loss'],flush=True)
    hits=probe(S[0],'read','mean',codec(),rows)
    save(CACHE/'diagnostic.npz',dict(ix=np.unique(b[0]),**compact(S[0],np.unique(b[0]))))
    write(REP/'small.json',dict(seed=71,hits=sum(hits),questions=len(hits),elapsed=time.time()-t,**ids(S),curve=hist))
    print(sum(hits),len(hits))
def first():
    for n in NAMES:
        a,s,o,t=info(n)
        if readj(OUT/n/'fit.json')[str(t)]['P0']<.80*512:
            run(n,tiny=True)
            b,y,rows=prepare_rows('P0',True)
            S=state(s);d=OUT/(n+'-tiny')
            rec=readj(d/'done.json')
            with np.load(d/'model.npz') as f:
                w=S[0]
                for k in w:
                    if k=='E':w[k][f['ix']]=f[k]
                    else:w[k][...]=f[k]
            assert fingerprint(w)==rec['w']
            h=probe(w,'read','mean',codec(),rows)
            write(REP/'underfit.json',dict(n=n,curve=readj(d/'curve.json'),hits=sum(h),total=len(h),done=rec))
            return
    write(REP/'underfit.json',dict(n=None))
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:first()
