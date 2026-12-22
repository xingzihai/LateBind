"""Check failed small runs without further training or confirmation calls."""
from eval5 import *
def diag(n):
    b,y,rows=prepare_rows('P0',True)
    if n=='test':
        seed=71;f=CACHE/'diagnostic.npz';ref=readj(REP/'small.json')
    else:
        seed=info(n)[1];f=OUT/(n+'-tiny')/'model.npz';ref=readj(REP/'underfit.json')
    w=state(seed)[0]
    with np.load(f) as v:
        for k in w:
            if k=='E':w[k][v['ix']]=v[k]
            else:w[k][...]=v[k]
    assert fingerprint(w)==ref.get('w',ref.get('done',{}).get('w'))
    zs=[];grad=[];loss=[]
    for j in range(0,len(rows),32):
        sub=rows[j:j+32]
        z=scores(w,'read','mean',codec(),sub)
        assert np.array_equal(z,shared(w,codec(),[u[:2] for u in sub],2))
        zs.append(z)
        v,g=objective(w,'read',tuple(x[j:j+32] for x in b),y[j:j+32],offset='mean')
        loss.append(float(v/64))
        for k,a in g.items():
            assert np.isfinite(a).all()
        grad.append({k:float(np.linalg.norm(g[k])/64) for k in ('E','span','0W','7W')})
    z=np.concatenate(zs)
    pred=free(z)
    rec,d=summary(rows,z,pred,2)
    assert rec['em']==ref['hits']
    assert not np.any((pred[:,0]<2)&(pred[:,1]!=pred[:,0]))
    result=dict(n=n,loss=float(np.mean(loss)),max_grad={k:max(a[k] for a in grad) for k in grad[0]},**{k:int(x) for k,x in rec.items()})
    result['margin_quantiles']=np.quantile(d['margin'],[.05,.5,.95]).tolist()
    print(result)
    write(REP/('diagnosis-'+n+'.json'),result)
if __name__=='__main__':diag(sys.argv[1])
