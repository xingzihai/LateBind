"""Only a diagnostic for the underfit Y-gate candidate, excluded from confirmation."""
from head4 import *
from private4 import pack as archive
from analyze4 import train_summary
def tiny():
    base='read-mean-Y-47-331-gate'
    n=base+'-tiny'
    assert json.loads((OUT/base/'done.json').read_text())['fit']<.8*512
    folder=OUT/n
    folder.mkdir(exist_ok=True)
    w,b,y,rows,c,batches,ix,meta=setup(n)
    w['mix']=np.zeros(1,dtype='f')
    assert len(rows)==256 and len(batches)==128
    for r,pos in zip(rows,y):assert extract(r[0],*pos)==r[2] and r[7][r[6]] in r[1]
    meta['files']['head4.py']=digest(DIR/'head4.py')
    m,v=moments(w)
    hist=[]
    for i,ids in enumerate(batches,1):
        hist.append(gate_step(w,m,v,tuple(z[ids] for z in b),y[ids],'read','mean',i))
        if i%16==0:write(folder/'curve.json',hist)
    weights=folder/'model.npz'
    np.savez_compressed(weights,ix=ix,full=fingerprint(w),**compact(w,ix))
    assert fingerprint(rebuild(n,weights))==fingerprint(w)
    hits=[]
    for i in range(0,len(rows),32):
        r=rows[i:i+32]
        hits.extend(bool(decode(x,z)[2]) for x,z in zip(r,score(w,base,c,r)))
    write(folder/'probe.json',hits)
    write(folder/'done.json',dict(meta=meta,sha=digest(weights),full=fingerprint(w),params=7082241,alpha=hist[-1]['alpha'],fit=sum(hits),fit_n=len(hits),by={},inputs=409600,labels=16384,seconds=sum(x['seconds'] for x in hist),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    train_summary([n],'gate-tiny')
    archive(n)
if __name__=='__main__':tiny()
