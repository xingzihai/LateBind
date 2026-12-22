"""Check loss/decoding alignment on training-only probes, without updating scores."""
from score3 import *
from p3data import train_rows
from metrics3 import events
def audit(names):
    dat=get('train')
    c=prepare('char')
    output={}
    for name in names:
        mode,offset,arm=name.split('-')[:3]
        w=load_weight(name)
        subset=train_rows(dat[:16],arm)
        canonical=list(records(dat[:16],'same'))
        rec=output[name]={}
        for o in ('now','next','mean'):
            v=probe(w,mode,o,c,subset)
            a=probe(w,mode,o,c,canonical)
            rec[o]=dict(own=sum(v),canonical=sum(a),four=int(np.array(a).reshape(-1,4).all(1).sum()),questions=len(a))
        nvalid=0; gap=0
        for j in range(0,len(canonical),32):
            rows=canonical[j:j+32]
            b,y=pack(c,rows)
            z=scores(w,mode,offset,c,rows)
            for i,(t,q,a,*_) in enumerate(rows):
                start,end=legal(b[1][i])
                assert np.sum((start==y[i,0])&(end==y[i,1]))==1
                assert np.all(np.isneginf(z[i,:,b[1][i]:]))
                assert t[y[i,0]-2:y[i,1]-1]==a
                nvalid+=1
            decoded=decode_rows(rows,z)[:,:2]
            assert np.array_equal(decoded,objective(w,mode,b,offset=offset))
            loss=objective(w,mode,b,y,offset=offset)[0]
            z=z.astype('d')
            nll=(np.logaddexp.reduce(z,axis=-1)-z[np.arange(len(y))[:,None],np.arange(2),y]).sum()
            gap=max(gap,float(abs(nll-loss)/y.size))
        assert gap<1e-5
        rec.update(n_valid=nvalid,endpoint_nll_gap=gap,training_offset=offset)
        print(name,rec[offset],gap,flush=True)
    write(REP/'underfit.json',output)
if __name__=='__main__':audit(sys.argv[1:])
