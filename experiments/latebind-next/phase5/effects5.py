"""Descriptive decomposition of observed, balanced six-run variation on development only."""
from data5 import *
import numpy as np
def effects():
    x=list(csv.DictReader((REP/'trajectory.csv').open()))
    out=[];changes=[]
    for p in ['last','rect4']:
        for a in 'BC':
            prev=None
            for step in [128,256,384,512]:
                items={r['model']:r for r in x if r['panel']==p and int(r['step'])==step}
                Y=np.array([int(items[name(a,s,o)]['all'])/512 for s,o in CONFIG]).reshape(2,3)*100
                mu=Y.mean()
                order=Y.mean(1,keepdims=True)-mu
                init=Y.mean(0,keepdims=True)-mu
                residual=Y-mu-order-init
                mse=lambda z:float(np.mean(z**2))
                assert abs(mse(order)+mse(init)+mse(residual)-mse(Y-mu))<1e-7
                out.append(dict(panel=p,arm=a,step=step,mean=mu,total_var=mse(Y-mu),seed_var=mse(init),
                      order_var=mse(order),interaction=mse(residual),zeros=int((Y==0).sum()),
                      max=Y.max(),worst=Y.mean(1).min(),median_gap=np.median(abs(Y[0]-Y[1]))))
                if prev is not None:
                    changes.append(dict(panel=p,arm=a,to_step=step,from_step=step-128,
                       up=int((Y>prev).sum()),down=int((Y<prev).sum()),delta=(Y-prev).mean(),
                       escaped_zero=int(((Y>0)&(prev==0)).sum()),became_zero=int(((Y==0)&(prev>0)).sum())))
                prev=Y
    table('dev-variance.csv',out);table('dev-transitions.csv',changes)
if __name__=='__main__':effects()
