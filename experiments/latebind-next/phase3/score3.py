"""Matched full-address scoring. References used only after unrestricted decoding."""
from fit3 import *
from p3data import PANELS
from net import encode
from metrics3 import outcomes
from functools import lru_cache
from collections import Counter
from io import BytesIO
from common import atomic
from zipfile import ZipFile

@lru_cache(None)
def legal(l):
    i,j=np.triu_indices(l-2)
    ok=j-i<10
    return np.r_[0,1,i[ok]+2],np.r_[0,1,j[ok]+2]

def hidden(w,mode,off,c,rows,masked=False):
    pairs=[(r[0],('某人'+r[1][2:] if masked else r[1])) for r in rows]
    x,l,end=inputs(c,pairs)
    h=encode(w,mode,x,np.zeros_like(x))[0]
    T=int(l.max())
    keys=h[:,:T]
    following=h[:,np.arange(T)+(np.arange(T)>=2)]
    if off=='next':keys=following
    elif off=='mean':keys=(keys+following)*.5
    else: raise ValueError(off)
    # Repeated texts have identical states through Q, including the last valid next-address.
    first=np.flatnonzero([a[0]==b[0] for a,b in zip(pairs,pairs[1:])])
    if len(first):
        assert all(np.array_equal(h[k,:l[k]+1],h[k+1,:l[k]+1]) for k in first)
    return keys,h[np.arange(len(x)),end],l,h

def scores(w,mode,off,c,rows,masked=False):
    keys,q,l,h=hidden(w,mode,off,c,rows,masked)
    z=((q@w['span']).reshape(len(q),2,-1)@keys.swapaxes(1,2))*keys.shape[-1]**-.5
    return np.where(np.arange(keys.shape[1])[None,None,:]<l[:,None,None],z,-np.inf)

def decode_rows(rows,z):
    out=[]
    for r,(s,e) in zip(rows,z,strict=True):
        t,q,y,i,m,swap,j,n,loc=r
        a,b=legal(len(t)+2)
        joint=s[a]+e[b]
        best=joint.argmax()
        start,end=a[best],b[best]
        # Candidate scores cannot affect best. For the third, log its own vs person zero separately.
        def value(v):
            f,g=address(t,v)
            return s[f]+e[g]
        gold=address(t,y)
        alt=address(t,loc[1-j if j<2 else 0])
        v=value(y); u=value(loc[1-j if j<2 else 0])
        correct=int(extract(t,start,end)==y)
        if correct: failure=0
        elif start<2:failure=1
        elif (start,end)==alt:failure=2
        elif end-start!=1: failure=3
        else:failure=4
        out.append((start,end,correct,failure,v,u,joint[best],joint[:2].max()))
    return np.array(out,dtype=np.float32)

def shape(data,panel):
    return data.reshape(-1,2,2,3 if panel=='third' else 2,8)
def compact_save(path,arr):
    f=BytesIO()
    np.savez_compressed(f,index=arr[:,:4].astype('uint8'),score=arr[:,4:].astype('f'))
    assert arr[:,:2].max()<256 and np.isfinite(arr).all()
    atomic(path,f.getvalue())
def unpack(path):
    with np.load(path,allow_pickle=False) as f:
        return np.column_stack((f['index'],f['score']))

def arrays(pred):
    x=pred[:,:,:,:2]
    out=outcomes(x[...,0]*256+x[...,1],x[...,2].astype(bool))
    diff=x[...,4].astype('d')-x[...,5]
    out['positive']=diff>0
    out['tie']=diff==0
    out['dual']=(diff>0).all(-1)
    out['bias_cancelled']=(diff.sum(-1)>0)
    out['G_tie']=diff.sum(-1)==0
    out['score_change_same']=(~out['changed'])&(diff.sum(-1)!=0)
    out['competition']=out['dual']&~out['both']
    out['correct_active']=out['em']&out['positive']
    for i,k in enumerate(['special','opponent','boundary','other'],1):
        out[k]=x[...,3]==i
        out['positive_'+k]=out[k]&out['positive']
    if pred.shape[3]==3:
        out['all_three']=pred[...,2].astype(bool).all(-1)
        out['all_six']=pred[...,2].astype(bool).all((2,3))
    return out,diff.mean(-1)
def counts(v):
    return {k:[int(a.sum()),a.size] for k,a in v.items()}
def summary(pred):
    vec,g=arrays(pred)
    return dict(counts=counts(vec),G_quantiles=np.quantile(g,[0,.05,.25,.5,.75,.95,1]).tolist())
def compare(original,neutral,yesterday):
    a=original[...,2].astype(bool)
    b=np.stack([neutral[...,2],yesterday[...,2]],-1).astype(bool)
    held=b&a[...,None]
    return dict(retained=[int(held.sum()),2*int(a.sum())],
                neutral_keep=[int(held[...,0].sum()),int(a.sum())],
                yesterday_keep=[int(held[...,1].sum()),int(a.sum())],
                stable_all=[int(held.sum()),2*a.size])

def load_weight(name):
    path=OUT/name/'model.npz'
    rec=json.loads((path.parent/'done.json').read_text())
    if path.exists():
        assert digest(path)==rec['sha256']
        return restore(name,path)
    links=json.loads((OUT/'packages.json').read_text())
    with ZipFile(OUT/links[name]) as z:
        raw=z.read(name+'/model.npz')
        assert hashlib.sha256(raw).hexdigest()==rec['sha256']
        return restore(name,BytesIO(raw))
def evaluate(name,split,data=None,scorer=None,panels=None):
    if split=='confirm':
        freeze=json.loads((REP/'freeze.json').read_text())
        assert name in freeze['models'] and all(digest(DIR/f)==v for f,v in freeze['code'].items())
    block=OUT/name/split
    block.mkdir(parents=True,exist_ok=True)
    done=block/'metrics.json'
    if done.exists():
        assert split=='dev'
        return
    start=time.perf_counter()
    if data is None:data=get(split)
    c=prepare('char')
    if scorer is None:
        mode,off=name.split('-')[:2]
        w=load_weight(name)
        scorer=lambda rows,mask:scores(w,mode,off,c,rows,mask)
    if panels is None:panels=['novel','neutral','yesterday','mask'] if name.endswith('907') else PANELS+['mask']
    logs={}
    pairs={}
    for panel in panels:
        path=block/(panel+'.npz')
        tag='novel' if panel=='mask' else panel
        rows=list(records(data,tag))
        t=time.perf_counter()
        if not path.exists():
            arr=[]
            for offset in range(0,len(rows),48):
                part=rows[offset:offset+48]
                logits=scorer(part,panel=='mask')
                if offset==0 and panel!='mask' and 'w' in locals():
                    x=inputs(c,[(r[0],r[1]) for r in part])
                    baseline=objective(w,mode,x,offset=name.split('-')[1])
                    assert np.array_equal(np.array(baseline),decode_rows(part,logits)[:,:2])
                arr.append(decode_rows(part,logits))
            compact_save(path,np.concatenate(arr))
        y=shape(unpack(path),panel)
        if panel in ['novel','neutral','yesterday']:pairs[panel]=y
        logs[panel]=dict(**summary(y),sha256=digest(path),n=len(rows),seconds=time.perf_counter()-t)
        print(name,split,panel,logs[panel]['counts']['four'],round(logs[panel]['seconds'],1),flush=True)
    base=logs['novel']['counts']
    base.update(compare(**dict(original=pairs['novel'],neutral=pairs['neutral'],yesterday=pairs['yesterday'])))
    assert logs['mask']['counts']['changed'][0]==0 and logs['mask']['counts']['four'][0]==0
    write(done,dict(name=name,split=split,panels=logs,seconds=time.perf_counter()-start,
                     peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':evaluate(sys.argv[1],sys.argv[2])
