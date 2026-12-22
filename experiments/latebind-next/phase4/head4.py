"""Development-triggered scalar interpolation. Derivative adapted from phase2/address.py."""
from train4 import *
from score4 import decode
from address import inputs,CFG,adam,lr_at,model,encode,norm_grad,attend_grad,recurrent_grad,outer,linear

def gated(w,mode,batch,targets=None,cfg=CFG,offset="next"):
    x,lens,final=batch
    train=targets is not None
    h,(last,layers)=encode(w,mode,x,np.zeros_like(x),cfg,train)
    B,T,D=h.shape
    ii=np.arange(B)
    query=h[ii,final]
    k=(query@w['span']).reshape(B,2,D)
    # At a literal position use the state after the following character, or Q.
    idx=np.arange(T)
    addr=np.minimum(idx+(idx>=2),T-1)
    alpha=1/(1+np.exp(-w['mix']))
    keys=alpha*h+(1-alpha)*h[:,addr]
    keys[:,:2]=h[:,:2]
    logits=(k@keys.swapaxes(1,2))*D**-.5
    logits=np.where(idx[None,None,:]<lens[:,None,None],logits,-np.inf)
    if not train:return logits[:,:,:max(lens)]
    logits-=logits.max(-1,keepdims=True)
    prob=np.exp(logits)
    denom=prob.sum(-1,keepdims=True)
    at=ii[:,None],np.arange(2)[None,:],targets
    loss=(np.log(denom[:,:,0])-logits[at]).sum(dtype='d')
    dl=prob/denom
    dl[at]-=1
    dl*=D**-.5
    dk=(dl@keys).reshape(B,-1)
    grad={'span':query.T@dk}
    r=dl.swapaxes(1,2)@k
    grad['mix']=(alpha*(1-alpha)*np.sum(r*(h-h[:,addr]),dtype=w['mix'].dtype)).reshape(1)
    g=r*alpha
    g[:,addr[:-1]]+=r[:,:-1]*(1-alpha)
    g[:,:2]=r[:,:2]
    g[ii,final]+=dk@w['span'].T
    g,grad['final']=norm_grad(last,g)
    for i in reversed(range(cfg['layers'])):
        j=str(i)
        n,ca,cm,y,u,cb,z,v,gate,r=layers.pop()
        grad[j+'R']=outer(r,g)
        dr=linear(g,w[j+'R'].T)
        dz=dr*v*gate*(1+z*(1-gate))
        dv=dr*z*gate
        gw=np.concatenate([dz,dv],-1)
        grad[j+'G']=outer(u,gw)
        gu,grad[j+'b']=norm_grad(cb,linear(gw,w[j+'G'].T))
        g+=gu
        grad[j+'O']=outer(y,g)
        dy=linear(g,w[j+'O'].T)
        ds=attend_grad(cm,dy) if mode=='attention' else recurrent_grad(cm,dy)
        grad[j+'W']=outer(n,ds)
        gn,grad[j+'a']=norm_grad(ca,linear(ds,w[j+'W'].T))
        g+=gn
    grad['E']=np.zeros_like(w['E'])
    np.add.at(grad['E'],x,g)
    return loss,grad

def gate_step(w,m,v,b,y,mode,offset,i):
    t=time.perf_counter()
    z,g=gated(w,mode,b,y,offset=offset)
    lr=lr_at(i,128,.0008)
    gn=adam(w,m,v,g,y.size,i,lr)
    if not np.isfinite(z+gn):raise FloatingPointError(i)
    return dict(step=i,loss=float(z/y.size),lr=lr,gn=gn,positions=int(sum(b[2]+1)),labels=int(y.size),
        alpha=float(1/(1+np.exp(-w["mix"][0]))),seconds=time.perf_counter()-t,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def train(n):
    start=time.monotonic()
    out=OUT/n
    out.mkdir(parents=True,exist_ok=True)
    mode=n.split('-')[0]
    w,b,y,rows,c,batches,ix,meta=setup(n)
    base=json.loads((OUT/n[:-5]/'done.json').read_text())
    for field in ['batch','input','initial']:assert base['meta'][field]==meta[field]
    meta['files']['head4.py']=digest(DIR/'head4.py')
    w['mix']=np.zeros(1,dtype='f')
    assert sum(z.size for z in w.values())==7082241
    weight=out/'model.npz'
    done=out/'done.json'
    if done.exists():
        r=json.loads(done.read_text())
        assert meta==r['meta'] and digest(weight)==r['sha']
        return
    m,v=moments(w)
    mid=out/'resume.npz'
    hist=resume(mid,meta,[w,m,v]) if mid.exists() else []
    for i,ids in enumerate(batches,1):
        if i<=len(hist):continue
        hist.append(gate_step(w,m,v,tuple(z[ids] for z in b),y[ids],mode,'mean',i))
        if i%16==0:
            print(n,i,round(hist[-1]['loss'],5),round(time.monotonic()-start,2),flush=True)
            write(out/'curve.json',hist)
            if i in (32,64,96):
                checkpoint(mid,meta,hist,ix,[w,m,v])
                if i==64 and n=='read-mean-H-11-331' and not (out/'mid.npz').exists():os.link(mid,out/'mid.npz')
    del m,v
    h=fingerprint(w)
    temp=out/'tmp.npz'
    np.savez_compressed(temp,ix=ix,full=h,**compact(w,ix))
    os.replace(temp,weight)
    assert fingerprint(rebuild(n,weight))==h
    hits=[]
    for i in range(0,512,32):
        rr=rows[i:i+32]
        hits.extend(bool(decode(r,z)[2]) for r,z in zip(rr,score(w,n,c,rr)))
    by=Counter()
    for row,hit in zip(rows,hits):
        k=relation(*row[7])
        by[k+'_n']+=1
        by[k+'_ok']+=int(hit)
    write(out/'probe.json',hits)
    record=dict(meta=meta,sha=digest(weight),full=h,params=7082241,alpha=float(1/(1+np.exp(-w["mix"][0]))),fit=sum(hits),fit_n=len(hits),by=by,
       labels=sum(r['labels'] for r in hist),inputs=sum(r['positions'] for r in hist),
       seconds=sum(r['seconds'] for r in hist),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    assert record['inputs']==409600 and record['labels']==16384
    write(done,record)
    mid.unlink(missing_ok=True)
    print('complete',n,sum(hits),len(hits),flush=True)
def rebuild(n,path):
    w=init(n)
    w['mix']=np.zeros(1,dtype='f')
    with np.load(path,allow_pickle=False) as a:
        for k in w:
            if k=='E':w[k][a['ix']]=a[k]
            else:w[k][...]=a[k]
        assert fingerprint(w)==str(a['full'])
    return w
def score(w,n,c,rows):
    return gated(w,'read',inputs(c,[r[:2] for r in rows]))
def checks():
    cfg=dict(CFG,width=8,layers=2,vocab=24,heads=2,ff=16)
    w=model('read',cfg,np.float64)
    b=np.array([[1,3,9,11,4,15,5,0],[1,3,10,11,12,4,16,5]]),np.array([4,5]),np.array([6,7])
    y=np.array([[2,3],[1,1]])
    z,u=objective(w,'read',b,y,cfg,'mean')
    w['mix']=np.zeros(1,dtype='d')
    q,g=gated(w,'read',b,y,cfg)
    assert z==q and all(np.allclose(g[k],r,atol=1e-12,rtol=0) for k,r in u.items())
    w['mix'][0]=.381
    _,g=gated(w,'read',b,y,cfg)
    errors={}
    for k,r in w.items():
        i=np.unravel_index(abs(g[k]).argmax(),r.shape)
        t=r[i]
        dif=[]
        for sign in (1,-1):
            r[i]=t+sign*1e-6
            dif.append(gated(w,'read',b,y,cfg)[0])
        r[i]=t
        errors[k]=float(abs((dif[0]-dif[1])/2e-6-g[k][i])/max(1,abs(g[k][i])))
    assert max(errors.values())<1e-5
    write(REP/'gate-check.json',dict(equal_at_zero=True,gradient=errors,sha=digest(Path(__file__))))
def run_gate(n):
    with (OUT/(n+'.log')).open('a') as f:
        subprocess.run([sys.executable,'-u',str(DIR/'head4.py'),n],stdout=f,stderr=subprocess.STDOUT,check=True)
    from private4 import pack
    pack(n)
    from score4 import batch
    batch('dev',[n],1)
if __name__=='__main__':
    r=json.loads((REP/'branch.json').read_text())
    assert r['head']=='gate' and r['arm']=='Y'
    if len(sys.argv)>1:
        assert sys.argv[1] in r['models']
        train(sys.argv[1])
    else:
        checks()
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(run_gate,r['models']))
        from analyze4 import train_summary
        train_summary(r['models'],'gate')
