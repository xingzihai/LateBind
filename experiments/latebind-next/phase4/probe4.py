"""Frozen-state ridge decodability diagnostic, separate from inference. No writes to models."""
from analyze4 import *
from net import encode
from address import inputs
def features(w,rows):
    c=prepare('char')
    data=defaultdict(list)
    labels=[]
    for a in range(0,len(rows),32):
        r=rows[a:a+32]
        x,l,end=inputs(c,[v[:2] for v in r])
        h=encode(w,'read',x,np.zeros_like(x))[0]
        ix=np.arange(len(r))
        assert all(v[1][:2] in v[7] for v in r)
        labels.extend([[S.index(v[1][0]),M.index(v[1][1])] for v in r])
        literal=np.array([addr(v[0],v[2])[0] for v in r])
        assert all(v[1].endswith('今天在哪？') for v in r)
        data['name'].append(h[ix,l+2])
        data['final'].append(h[ix,end])
        data['query'].append(h[ix,end]@w['span'])
        data['oracle_key'].append((h[ix,literal]+h[ix,literal+1])*.5)
        data['before_name'].append(h[ix,l])
    return {k:np.vstack(v).astype('d') for k,v in data.items()},np.array(labels)
def subset(d,p):return [v for v in view(d[:128],p) if v[4:6]==(0,0)]
def run(n,split):
    d=get(split)
    w=load(n)
    x,y=features(w,subset(get('train'),'diff'))
    fit={}
    for k,v in x.items():
        mu=v.mean(0)
        sig=v.std(0)+1e-6
        u=(v-mu)/sig
        target=np.eye(8)[y].reshape(len(y),16)
        bias=target.mean(0)
        # Dual ridge with lambda = 0.1 times the input dimension.
        fit[k]=mu,sig,u.T@np.linalg.solve(u@u.T+np.eye(len(u))*.1*u.shape[1],target-bias),bias
    result=[]
    for p in MAIN+['seen']:
        z,labels=features(w,subset(d,p))
        for k,v in z.items():
            mu,sig,coef,bias=fit[k]
            pred=(((v-mu)/sig@coef+bias).reshape(-1,2,8)).argmax(-1)
            hit=pred==labels
            result.append(dict(model=n,panel=p,state=k,n=len(hit),first=int(hit[:,0].sum()),last=int(hit[:,1].sum()),whole=int(hit.all(1).sum())))
    write(OUT/n/split/'probe.json',result)
def report(split):
    records=[]
    for n in CORE[:6]:records+=json.loads((OUT/n/split/'probe.json').read_text())
    table(split+'-probe.csv',records)
if __name__=='__main__':
    if sys.argv[1]=='report':report(sys.argv[2])
    else:
        for n in sys.argv[2:]:run(n,sys.argv[1])
