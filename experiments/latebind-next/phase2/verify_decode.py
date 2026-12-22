from inference import *
from mixture import init_model,pack,objective
from shortcuts import REPORT
from common import write
from segmentation import prepare

def run():
    c=prepare('char')
    rows=[dict(text=t,q=q,a=a) for t,q,a in [
        ('红盒在南京，南京有红盒。','红盒在哪？','南京'),
        ('小王今天在杭州。','昨天呢？','信息不足'),
        ('甲在丙和乙之间。','甲在哪里？','丙和乙之间')]]
    results={}
    for m in ['read','post','multi','attention']:
        w=init_model(m,11)
        for head in ('generate','token','span'):
            batch=pack(c,rows,head)
            ref=objective(w,m,batch,head,back=False)[0]
            total=0.
            peak=0.
            for row in rows:
                t,q,y=row['text'],row['q'],row['a']
                ids,ls,ns=prepare_inputs(c,[(t,q)])
                cell=(Recurrent if m in ('read','post') else ExtraCell)(w,m,1)
                h=cell.ingest(ids)
                direct=encode(w,m,ids,np.zeros_like(ids))[0]
                peak=max(peak,float(np.max(abs(h-direct))))
                keys,pay=complete(ids,ns,h,4 if head=='span' else 1)
                z=h[:,-1]
                state=Marginal(1)
                for label in c.encode(y)+[END]:
                    pg,pc,_=propose(w,z,keys,pay,head)
                    x,dist=state.advance(pg,pc,pay,[label])
                    total-=np.log(dist[0,label])
                    z=cell.ingest(x[:,None])[:,0]
            err=abs(ref-total)
            assert err<1e-4 and peak<1e-4,(m,head,err,peak)
            results[m+'-'+head]=dict(nll_gap=float(err),state_gap=peak)
    write(REPORT/'decode-check.json',results)
    print(results)

if __name__=='__main__': run()
