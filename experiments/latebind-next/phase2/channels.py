"""Posterior over emission modes, excluding the compulsory END action."""
import numpy as np,json,argparse
from collections import defaultdict
from shortcuts import OUT,REPORT,read,write
from common import digest
from segmentation import prepare
from inference import load,propose,complete,Recurrent
from mixture import pack,latent,head_loss
from mix_eval import category

def paths(y,gen,copy,pay):
    # bit 0: any generation, bit 1: any copy
    f=np.zeros((len(y)+1,4),'d')
    f[0,0]=1.
    for t,k in enumerate(y):
        for z,p in enumerate(f[t]):
            f[t+1,z|1]+=p*gen[t,k]
        for j in np.flatnonzero(pay[:,0]==k):
            for a,r in enumerate(copy[t,j]):
                if t+a>=len(y) or pay[j,a]!=y[t+a]: break
                f[t+a+1,2]+=r*(f[t,0]+f[t,2])
                f[t+a+1,3]+=r*(f[t,1]+f[t,3])
    assert f[-1].sum()>0 and not f[-1,0]
    return f[-1,1:]/f[-1].sum(),f[-1].sum()

def run(head,seed):
    name=f'mix-read-{head}-{seed}'
    rows=list(read(OUT/'confirm.jsonl'))
    preds=list(read(OUT/(name+'-confirm.answers')))
    assert len(rows)==len(preds)
    c=prepare('char')
    path=OUT/(name+'.npz')
    assert digest(path)==json.loads((REPORT/(name+'-confirm.json')).read_text())['weights_sha256']
    w=load(path)
    buckets=defaultdict(list)
    gaps=[]
    for off in range(0,len(rows),32):
        b=rows[off:off+32]
        data=pack(c,b,head)
        ids,ys,pos,loc,_=data
        n,ns,lens=loc.T
        h=Recurrent(w,'read',len(b)).ingest(ids,lens)
        keys,pay=complete(ids,n,h,1 if head=='token' else 4)
        pg,pc=[],[]
        for t in range(ys.shape[1]):
            g,d,_=propose(w,h[np.arange(len(b)),pos[:,t]],keys,pay,head)
            pg.append(g)
            pc.append(d)
        loss=0.
        for i,r in enumerate(b):
            t=ns[i]-1
            probs,prob=paths(ys[i,:t],np.array(pg)[:,i],np.array(pc)[:,i],pay[i])
            loss-=np.log(prob*float(pg[t][i,ys[i,t]]))
            for k in ['all',category(r),r['kind']]:
                buckets[k].append(probs)
                if preds[off+i]==r['a']: buckets[k+'-correct'].append(probs)
        expected=head_loss(w,h,data,head)[0]
        gaps.append(abs(loss-expected)/len(b))
    assert max(gaps)<1e-4
    result={k:dict(n=len(v),generate=g,copy=d,mixed=m) for k,v in buckets.items()
            for g,d,m in [np.mean(v,0)]}
    write(REPORT/(name+'-channels.json'),dict(max_loss_gap_per_example=max(gaps),posterior=result))
    print(name,result['all'],result.get('composed-correct'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('head',choices=['token','span'])
    p.add_argument('seed',type=int)
    args=p.parse_args()
    run(args.head,args.seed)
