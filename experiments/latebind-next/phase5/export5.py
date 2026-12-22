"""Export saved predictions and full-address competition to a new private CSV. No forward pass."""
from eval5 import *
import argparse
def export(n,i,p,split,dest):
    assert p in eval_panels(n,i,split)
    rows,z,pred,*_=retrieve(n,i,p,split)
    left,right=legal(z.shape[-1])
    with open(dest,'x',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        classes=['ok','person','yesterday','endpoint','punctuation','other','special']
        wr.writerow('story mirror swap person text question answer output start end category'.split()+
            [k+'_'+u for k in classes for u in ['score','rank','start','end']])
        for (t,q,y,c,m,s,j,ns,places),a,(l,r) in zip(rows,z,pred,strict=True):
            old=[t.split('昨天'+u+'在',1)[1][:2] for u in ns]
            scores=a[0,left]+a[1,right]
            best={}
            for idx in np.argsort(-scores,kind='stable'):
                b,e=int(left[idx]),int(right[idx])
                category=classify(t,y,places,old,b,e)
                if category not in best:
                    best[category]=[float(scores[idx]),1+int(np.sum(scores>scores[idx])),b,e]
                if len(best)==len(classes):break
            wr.writerow([c,m,s,j,t,q,y,extract(t,int(l),int(r)),l,r,classify(t,y,places,old,int(l),int(r))]+
                        sum((best.get(k,['']*4) for k in classes),[]))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('model',choices=NAMES)
    a.add_argument('step',type=int)
    a.add_argument('panel')
    a.add_argument('split',choices=['dev','confirm'])
    a.add_argument('new_csv')
    v=a.parse_args()
    export(v.model,v.step,v.panel,v.split,v.new_csv)
